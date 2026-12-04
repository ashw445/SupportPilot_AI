from datetime import datetime, timedelta, timezone
import io
import json
import os
import re
import sys
import joblib
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory

from classifier import classify_text
from config import KB_FILE_PATH
from database import (
    VALID_STATUSES,
    delete_ticket,
    get_all_tickets,
    get_ticket_stats,
    initialize_database,
    insert_ticket,
    update_ticket_status,
)
from models.schemas import SystemMetrics, Ticket
from rag.csv_handler import (
    export_enriched_tickets_to_csv,
    export_kb_to_csv,
    import_kb_from_csv,
)
from rag.pipeline import RAGPipeline
from rag.retriever import KnowledgeRetriever

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "support_pilot_secret_key")

MODEL_PATH = os.path.join("models", "ticket_classifier.pkl")
TRAINING_DATA_PATH = os.path.join("data", "training_data.json")
DB_PATH = "tickets.db"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RESOLVED_WINDOWS_HOURS: dict[str, int] = {
    "24h": 24,
    "48h": 48,
    "7d": 24 * 7,
}


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"Error: '{MODEL_PATH}' not found. Run 'python train_model.py' first.")
        sys.exit(1)
    except Exception as exc:
        print(f"Error loading model: {exc}")
        sys.exit(1)


def load_initial_kb() -> list[dict]:
    if os.path.exists(KB_FILE_PATH):
        with open(KB_FILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    return []


def load_training_data(path: str = TRAINING_DATA_PATH) -> list[dict]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    return []


def _parse_timestamp(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(raw, fmt)
                    break
                except ValueError:
                    dt = None
            if dt is None:
                return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_ticket_resolved_within(ticket: dict, window_key: str) -> bool:
    hours = RESOLVED_WINDOWS_HOURS.get(window_key)
    if hours is None:
        return True

    status = str(ticket.get("status", "")).strip().lower()
    if status not in {"resolved", "closed"}:
        return False

    for field in ("resolved_at", "closed_at", "updated_at", "created_at"):
        dt = _parse_timestamp(ticket.get(field))
        if dt is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
            return dt >= cutoff
    return False


initialize_database(DB_PATH)
model = load_model()
knowledge_base: list[dict] = load_initial_kb()
training_data: list[dict] = load_training_data(TRAINING_DATA_PATH)
metrics = SystemMetrics(retrieval_accuracy=0.92, resolution_rate=0.78)
retriever = KnowledgeRetriever(knowledge_base, training_data=training_data)
pipeline = RAGPipeline(
    retriever=retriever,
    metrics=metrics,
    training_data=training_data,
)
rag_resolutions_by_ticket: dict[int, dict] = {}


def rebuild_retriever() -> None:
    global retriever, pipeline
    retriever = KnowledgeRetriever(knowledge_base, training_data=training_data)
    pipeline = RAGPipeline(
        retriever=retriever,
        metrics=metrics,
        training_data=training_data,
    )


def serialize_rag_result(result: dict | None) -> dict | None:
    if not result:
        return None
    docs = []
    for d in result.get("retrieved_documents", []):
        docs.append(
            {
                "id": getattr(d, "id", ""),
                "title": getattr(d, "title", ""),
                "score": round(float(getattr(d, "score", 0.0)), 3),
            }
        )
    analysis = result.get("analysis")
    keywords = list(getattr(analysis, "keywords", [])) if analysis else []
    return {
        "status": result.get("status", ""),
        "resolution": result.get("resolution", ""),
        "keywords": keywords,
        "retrieved_documents": docs,
    }


def run_rag_for_db_ticket(ticket_dict: dict) -> dict:
    rag_ticket = Ticket(
        id=str(ticket_dict.get("ticket_id", "")),
        title=str(ticket_dict.get("title", "")),
        description=str(ticket_dict.get("description", "")),
        category=str(ticket_dict.get("category", "General")),
        priority=str(ticket_dict.get("priority", "Medium")),
    )
    result = pipeline.run(rag_ticket)
    ticket_id = ticket_dict.get("ticket_id")
    if ticket_id is not None:
        rag_resolutions_by_ticket[int(ticket_id)] = result
    return result


def process_and_save_ticket(
    employee_name: str,
    email: str,
    department: str,
    title: str,
    description: str,
) -> int | None:
    full_text = f"{title}: {description}"
    prediction = classify_text(full_text, model)
    if not prediction:
        return None

    try:
        ticket_id = insert_ticket(
            employee_name=employee_name,
            email=email,
            department=department,
            title=title,
            description=description,
            category=prediction["category"],
            severity=prediction["severity"],
            priority=prediction["priority"],
            confidence=prediction["confidence"],
            db_path=DB_PATH,
        )
        run_rag_for_db_ticket(
            {
                "ticket_id": ticket_id,
                "title": title,
                "description": description,
                "category": prediction["category"],
                "priority": prediction["priority"],
            }
        )
        return int(ticket_id)
    except Exception as exc:
        print(f"Database error: {exc}")
        return None


@app.route("/", methods=["GET"])
def index():
    return send_from_directory("templates", "index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    status_filter = request.args.get("status", "All")
    priority_filter = request.args.get("priority", "All")
    search_query = request.args.get("q", "").strip()
    resolved_within = request.args.get("resolved_within", "").strip().lower()

    tickets = get_all_tickets(
        DB_PATH,
        status_filter=status_filter,
        priority_filter=priority_filter,
        search_query=search_query,
    )
    if resolved_within in RESOLVED_WINDOWS_HOURS:
        tickets = [
            t for t in tickets if is_ticket_resolved_within(t, resolved_within)
        ]

    stats = get_ticket_stats(DB_PATH)
    all_tickets = get_all_tickets(DB_PATH)

    status_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    priority_counts: dict[str, int] = {}

    for item in all_tickets:
        status = str(item.get("status", "Unknown"))
        category = str(item.get("category", "Unknown"))
        priority = str(item.get("priority", "Unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        category_counts[category] = category_counts.get(category, 0) + 1
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

    chart_data = {
        "status": {
            "labels": list(status_counts.keys()),
            "values": list(status_counts.values()),
        },
        "category": {
            "labels": list(category_counts.keys()),
            "values": list(category_counts.values()),
        },
        "priority": {
            "labels": list(priority_counts.keys()),
            "values": list(priority_counts.values()),
        },
    }

    total_tickets = len(all_tickets)
    resolved_count = sum(
        1
        for item in all_tickets
        if str(item.get("status", "")).strip().lower() in {"resolved", "closed"}
    )
    resolved_24h = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "24h"))
    resolved_48h = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "48h"))
    resolved_7d = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "7d"))

    pending_count = total_tickets - resolved_count
    resolution_rate = (resolved_count / total_tickets) * 100 if total_tickets else 0

    confidence_values = []
    for item in all_tickets:
        try:
            confidence = float(item.get("confidence", 0))
            if 0 <= confidence <= 1:
                confidence *= 100
            confidence_values.append(confidence)
        except (TypeError, ValueError):
            continue

    average_confidence = (
        sum(confidence_values) / len(confidence_values) if confidence_values else 0
    )

    serialized_tickets = []
    for ticket in tickets:
        tid = int(ticket["ticket_id"])
        if tid not in rag_resolutions_by_ticket:
            run_rag_for_db_ticket(ticket)
        ticket_copy = dict(ticket)
        ticket_copy["rag"] = serialize_rag_result(rag_resolutions_by_ticket.get(tid))
        serialized_tickets.append(ticket_copy)

    return jsonify(
        {
            "tickets": serialized_tickets,
            "stats": stats,
            "chart_data": chart_data,
            "valid_statuses": sorted(VALID_STATUSES),
            "kb_count": len(knowledge_base),
            "training_data_count": len(training_data),
            "total_tickets": total_tickets,
            "resolved_count": resolved_count,
            "resolved_windows": {
                "24h": resolved_24h,
                "48h": resolved_48h,
                "7d": resolved_7d,
            },
            "pending_count": pending_count,
            "resolution_rate": round(resolution_rate, 2),
            "average_confidence": round(average_confidence, 2),
        }
    )


@app.route("/resolve_ticket/<int:ticket_id>", methods=["POST"])
def resolve_ticket(ticket_id: int):
    tickets = get_all_tickets(DB_PATH)
    target = next((t for t in tickets if int(t["ticket_id"]) == ticket_id), None)
    if target:
        run_rag_for_db_ticket(target)
        return jsonify(
            {"ok": True, "message": f"Generated RAG resolution for Ticket #{ticket_id}."}
        )
    return jsonify({"ok": False, "message": f"Ticket #{ticket_id} not found."}), 404


@app.route("/submit", methods=["POST"])
def submit():
    employee_name = request.form.get("employee_name", "").strip()
    email = request.form.get("email", "").strip()
    department = request.form.get("department", "").strip()
    title = request.form.get("title", "").strip()
    description = request.form.get("description", "").strip()

    if not all([employee_name, email, department, title, description]):
        return jsonify({"ok": False, "message": "All fields are required."}), 400

    if not EMAIL_PATTERN.match(email):
        return jsonify({"ok": False, "message": "Invalid email address format."}), 400

    ticket_id = process_and_save_ticket(
        employee_name, email, department, title, description
    )
    if ticket_id:
        return jsonify(
            {
                "ok": True,
                "message": f"Ticket created and RAG resolution generated! (ID: {ticket_id})",
            }
        )
    return (
        jsonify({"ok": False, "message": "Ticket could not be classified or saved."}),
        500,
    )


@app.route("/upload_csv", methods=["POST"])
def upload_csv():
    file = request.files.get("csv_file")
    if not file or file.filename == "":
        return (
            jsonify({"ok": False, "message": "Please select a CSV file to upload."}),
            400,
        )

    try:
        df = pd.read_csv(file, dtype=str).fillna("")
    except Exception as exc:
        return jsonify({"ok": False, "message": f"Error reading CSV file: {exc}"}), 400

    required_cols = {"Employee Name", "Email", "Department", "Title", "Description"}
    missing = required_cols - set(df.columns)
    if missing:
        return (
            jsonify(
                {
                    "ok": False,
                    "message": f"CSV is missing required columns: {', '.join(sorted(missing))}",
                }
            ),
            400,
        )

    created_count = 0
    skipped_count = 0

    for _, row in df.iterrows():
        name = row["Employee Name"].strip()
        email = row["Email"].strip()
        dept = row["Department"].strip()
        title = row["Title"].strip()
        desc = row["Description"].strip()

        if not all([name, email, dept, title, desc]) or not EMAIL_PATTERN.match(email):
            skipped_count += 1
            continue

        if process_and_save_ticket(name, email, dept, title, desc):
            created_count += 1
        else:
            skipped_count += 1

    return jsonify(
        {
            "ok": True,
            "message": f"CSV processed: {created_count} tickets created, {skipped_count} skipped.",
        }
    )


@app.route("/upload_kb_csv", methods=["POST"])
def upload_kb_csv():
    file = request.files.get("kb_csv_file")
    if not file or file.filename == "":
        return (
            jsonify(
                {
                    "ok": False,
                    "message": "Please select a Knowledge Base CSV file to upload.",
                }
            ),
            400,
        )

    try:
        imported_docs = import_kb_from_csv(file.stream)
        replace = request.form.get("replace_kb") == "1"

        if replace:
            knowledge_base.clear()
            knowledge_base.extend(imported_docs)
        else:
            by_id = {doc["id"]: doc for doc in knowledge_base}
            for doc in imported_docs:
                by_id[doc["id"]] = doc
            knowledge_base.clear()
            knowledge_base.extend(by_id.values())

        rebuild_retriever()
        rag_resolutions_by_ticket.clear()
        return jsonify(
            {
                "ok": True,
                "message": f"Imported {len(imported_docs)} KB articles via pandas.",
            }
        )
    except Exception as exc:
        return (
            jsonify({"ok": False, "message": f"Error importing KB CSV: {exc}"}),
            400,
        )


@app.route("/export_kb_csv", methods=["GET"])
def export_kb_csv():
    csv_data = export_kb_to_csv(knowledge_base)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=knowledge_base_export.csv"
        },
    )


@app.route("/update_status/<int:ticket_id>", methods=["POST"])
def change_status(ticket_id: int):
    new_status = request.form.get("status", "").strip()
    try:
        if update_ticket_status(ticket_id, new_status, DB_PATH):
            return jsonify(
                {
                    "ok": True,
                    "message": f"Ticket #{ticket_id} updated to '{new_status}'.",
                }
            )
        return jsonify({"ok": False, "message": f"Ticket #{ticket_id} not found."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "message": str(exc)}), 400


@app.route("/delete_ticket/<int:ticket_id>", methods=["POST"])
def remove_ticket(ticket_id: int):
    if delete_ticket(ticket_id, DB_PATH):
        rag_resolutions_by_ticket.pop(ticket_id, None)
        return jsonify({"ok": True, "message": f"Ticket #{ticket_id} deleted."})
    return jsonify({"ok": False, "message": f"Ticket #{ticket_id} not found."}), 404


@app.route("/export_csv", methods=["GET"])
def export_csv():
    status_filter = request.args.get("status", "All")
    priority_filter = request.args.get("priority", "All")
    search_query = request.args.get("q", "").strip()
    include_rag = request.args.get("include_rag", "1") == "1"

    tickets = get_all_tickets(
        DB_PATH,
        status_filter=status_filter,
        priority_filter=priority_filter,
        search_query=search_query,
    )

    if include_rag:
        enriched = []
        for t in tickets:
            tid = int(t["ticket_id"])
            rag_info = rag_resolutions_by_ticket.get(tid) or run_rag_for_db_ticket(t)
            matched_kb = "; ".join(
                f"{d.id}: {d.title} ({d.score:.2f})"
                for d in rag_info["retrieved_documents"]
            )
            enriched.append(
                {
                    **t,
                    "rag_keywords": ", ".join(rag_info["analysis"].keywords),
                    "matched_kb_articles": matched_kb,
                    "rag_status": rag_info["status"],
                    "suggested_resolution": rag_info["resolution"],
                }
            )
        csv_payload = export_enriched_tickets_to_csv(enriched)
    else:
        df = pd.DataFrame(tickets)
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        csv_payload = buffer.getvalue()

    return Response(
        csv_payload,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=support_tickets_export.csv"
        },
    )


if __name__ == "__main__":
    app.run(debug=True)