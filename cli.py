import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import os
import re
import sys
import joblib
import pandas as pd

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

MODEL_PATH = os.path.join("models", "ticket_classifier.pkl")
TRAINING_DATA_PATH = os.path.join("data", "training_data.json")
DB_PATH = "tickets.db"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RESOLVED_WINDOWS_HOURS: dict[str, tuple[int, str]] = {
    "24h": (24, "Last 24 Hours"),
    "48h": (48, "Last 48 Hours"),
    "7d": (24 * 7, "Last 7 Days"),
}


def load_model(model_path: str = MODEL_PATH):
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        print(f"File {model_path} not found. Run 'python train_model.py' first.")
        sys.exit(1)
    except Exception as exc:
        print(f"Error loading model: {exc}")
        sys.exit(1)


def load_initial_kb(kb_path: str = KB_FILE_PATH) -> list[dict]:
    if os.path.exists(kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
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
    window = RESOLVED_WINDOWS_HOURS.get(window_key)
    if window is None:
        return True

    hours, _ = window
    status = str(ticket.get("status", "")).strip().lower()
    if status not in {"resolved", "closed"}:
        return False

    for field in ("resolved_at", "closed_at", "updated_at", "created_at"):
        dt = _parse_timestamp(ticket.get(field))
        if dt is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
            return dt >= cutoff
    return False


def build_rag_pipeline(
    kb_path: str = KB_FILE_PATH,
    training_data_path: str = TRAINING_DATA_PATH,
) -> tuple[list[dict], list[dict], SystemMetrics, RAGPipeline]:
    knowledge_base = load_initial_kb(kb_path)
    training_data = load_training_data(training_data_path)
    metrics = SystemMetrics(retrieval_accuracy=0.92, resolution_rate=0.78)
    retriever = KnowledgeRetriever(knowledge_base, training_data=training_data)
    pipeline = RAGPipeline(
        retriever=retriever,
        metrics=metrics,
        training_data=training_data,
    )
    return knowledge_base, training_data, metrics, pipeline


def input_not_empty(prompt: str, field: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print(f"{field} cannot be empty. Please try again.")


def input_valid_email(prompt: str) -> str:
    while True:
        email = input_not_empty(prompt, "Email")
        if EMAIL_PATTERN.match(email):
            return email
        print("Invalid email format. Please try again.")


def run_rag_on_ticket(
    pipeline: RAGPipeline,
    ticket_id: str | int,
    title: str,
    description: str,
    category: str,
    priority: str,
) -> dict:
    rag_ticket = Ticket(
        id=str(ticket_id),
        title=title,
        description=description,
        category=category,
        priority=priority,
    )
    return pipeline.run(rag_ticket)


def process_and_save_ticket(
    model,
    pipeline: RAGPipeline,
    employee_name: str,
    email: str,
    department: str,
    title: str,
    description: str,
    db_path: str = DB_PATH,
) -> tuple[int | None, dict | None]:
    full_text = f"{title}: {description}"
    prediction = classify_text(full_text, model)
    if not prediction:
        print(f"Ticket '{title}' could not be classified.")
        return None, None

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
            db_path=db_path,
        )
        rag_result = run_rag_on_ticket(
            pipeline=pipeline,
            ticket_id=ticket_id,
            title=title,
            description=description,
            category=prediction["category"],
            priority=prediction["priority"],
        )
        return int(ticket_id), rag_result
    except Exception as exc:
        print(f"Database error: {exc}")
        return None, None


def submit_ticket(
    model,
    pipeline: RAGPipeline,
    employee_name: str | None = None,
    email: str | None = None,
    department: str | None = None,
    title: str | None = None,
    description: str | None = None,
    db_path: str = DB_PATH,
):
    name = (
        employee_name.strip()
        if employee_name and employee_name.strip()
        else input_not_empty("Enter the employee name: ", "Employee Name")
    )
    if email and email.strip():
        cleaned_email = email.strip()
        if not EMAIL_PATTERN.match(cleaned_email):
            print("Invalid email format.")
            return
        valid_email = cleaned_email
    else:
        valid_email = input_valid_email("Enter the email address of the employee: ")

    dept = (
        department.strip()
        if department and department.strip()
        else input_not_empty("Enter the department of the employee: ", "Department")
    )
    issue_title = (
        title.strip()
        if title and title.strip()
        else input_not_empty("Enter the title of the issue: ", "Title")
    )
    issue_desc = (
        description.strip()
        if description and description.strip()
        else input_not_empty("Enter the description of the issue: ", "Description")
    )

    ticket_id, rag_result = process_and_save_ticket(
        model, pipeline, name, valid_email, dept, issue_title, issue_desc, db_path=db_path
    )
    if ticket_id and rag_result:
        print(f"Ticket created successfully! ID: {ticket_id}")
        print(f"RAG Status: {rag_result['status']}")
        print(rag_result["resolution"])


def submit_tickets_from_csv(
    model,
    pipeline: RAGPipeline,
    csv_file: str | None = None,
    db_path: str = DB_PATH,
):
    target_csv = csv_file or (
        input("Enter CSV file path [employee_data.csv]: ").strip() or "employee_data.csv"
    )
    try:
        df = pd.read_csv(target_csv, dtype=str).fillna("")
    except FileNotFoundError:
        print(f"Error: '{target_csv}' not found.")
        return
    except Exception as exc:
        print(f"Error reading '{target_csv}': {exc}")
        return

    required_cols = {"Employee Name", "Email", "Department", "Title", "Description"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"Error: CSV is missing required columns: {', '.join(sorted(missing))}")
        return

    created_count = 0
    skipped_count = 0

    for idx, row in df.iterrows():
        name = str(row["Employee Name"]).strip()
        email = str(row["Email"]).strip()
        dept = str(row["Department"]).strip()
        title = str(row["Title"]).strip()
        desc = str(row["Description"]).strip()

        if not all([name, email, dept, title, desc]) or not EMAIL_PATTERN.match(email):
            print(f"Row {idx + 1} skipped: missing fields or invalid email ({email}).")
            skipped_count += 1
            continue

        ticket_id, rag_result = process_and_save_ticket(
            model, pipeline, name, email, dept, title, desc, db_path=db_path
        )
        if ticket_id:
            created_count += 1
            status = rag_result["status"] if rag_result else "N/A"
            print(f"Row {idx + 1}: Ticket created! ID: {ticket_id} | RAG: {status}")
        else:
            skipped_count += 1

    print(f"CSV processed: {created_count} tickets created, {skipped_count} skipped.")


def view_tickets(
    pipeline: RAGPipeline,
    status_filter: str = "All",
    priority_filter: str = "All",
    search_query: str = "",
    resolved_within: str | None = None,
    db_path: str = DB_PATH,
):
    tickets = get_all_tickets(
        db_path,
        status_filter=status_filter,
        priority_filter=priority_filter,
        search_query=search_query,
    )
    if resolved_within in RESOLVED_WINDOWS_HOURS:
        tickets = [
            t for t in tickets if is_ticket_resolved_within(t, resolved_within)
        ]

    if not tickets:
        print("No matching tickets found.")
        return

    header_suffix = ""
    if resolved_within in RESOLVED_WINDOWS_HOURS:
        header_suffix = f" [Resolved: {RESOLVED_WINDOWS_HOURS[resolved_within][1]}]"

    print("\n" + "-" * 75)
    if header_suffix:
        print(f"Showing {len(tickets)} ticket(s){header_suffix}")
    for t in tickets:
        rag_result = run_rag_on_ticket(
            pipeline=pipeline,
            ticket_id=t["ticket_id"],
            title=t["title"],
            description=t["description"],
            category=t["category"],
            priority=t["priority"],
        )
        conf_val = float(t.get("confidence", 0))
        conf_pct = int(conf_val * 100) if conf_val <= 1 else int(conf_val)
        first_line = (
            rag_result["resolution"].splitlines()[0] if rag_result["resolution"] else ""
        )
        print(
            f"[{t['ticket_id']}] {t['title']} | {t['category']} ({conf_pct}%) | "
            f"{t['severity']} ({t['priority']}) | Status: {t['status']} | "
            f"By: {t['employee_name']} ({t['department']}) at {t.get('created_at', 'N/A')}"
        )
        print(f"  RAG ({rag_result['status']}): {first_line}")
    print("-" * 75 + "\n")


def view_recently_resolved_tickets(
    pipeline: RAGPipeline,
    window_key: str | None = None,
    db_path: str = DB_PATH,
):
    selected = (window_key or "").strip().lower()
    if selected not in RESOLVED_WINDOWS_HOURS:
        print("Select resolved timeframe:")
        print("  1. Last 24 hours (24h)")
        print("  2. Last 48 hours (48h)")
        print("  3. Last 7 days (7d)")
        choice = input("Enter choice (1-3) [1]: ").strip() or "1"
        mapping = {"1": "24h", "2": "48h", "3": "7d"}
        selected = mapping.get(choice, "24h")

    view_tickets(
        pipeline,
        status_filter="All",
        priority_filter="All",
        search_query="",
        resolved_within=selected,
        db_path=db_path,
    )


def show_analytics(db_path: str = DB_PATH):
    all_tickets = get_all_tickets(db_path)
    total_tickets = len(all_tickets)
    if total_tickets == 0:
        print("No ticket data available for analytics.")
        return

    resolved_count = sum(
        1
        for item in all_tickets
        if str(item.get("status", "")).strip().lower() in {"resolved", "closed"}
    )
    resolved_24h = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "24h"))
    resolved_48h = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "48h"))
    resolved_7d = sum(1 for item in all_tickets if is_ticket_resolved_within(item, "7d"))

    pending_count = total_tickets - resolved_count
    resolution_rate = (resolved_count / total_tickets) * 100

    confidence_values = []
    status_counts = {}
    category_counts = {}
    priority_counts = {}

    for item in all_tickets:
        status = str(item.get("status", "Unknown"))
        category = str(item.get("category", "Unknown"))
        priority = str(item.get("priority", "Unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        category_counts[category] = category_counts.get(category, 0) + 1
        priority_counts[priority] = priority_counts.get(priority, 0) + 1

        try:
            conf = float(item.get("confidence", 0))
            if 0 <= conf <= 1:
                conf *= 100
            confidence_values.append(conf)
        except (TypeError, ValueError):
            continue

    avg_conf = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0

    print("\n" + "=" * 60)
    print("Ticket Analytics Summary")
    print("=" * 60)
    print(f"Total Tickets        : {total_tickets}")
    print(f"Resolved / Closed    : {resolved_count}")
    print(f"  - Last 24 Hours    : {resolved_24h}")
    print(f"  - Last 48 Hours    : {resolved_48h}")
    print(f"  - Last 7 Days      : {resolved_7d}")
    print(f"Pending / Other      : {pending_count}")
    print(f"Resolution Rate      : {resolution_rate:.2f}%")
    print(f"Avg Model Confidence : {avg_conf:.2f}%")
    print("-" * 60)
    print("By Status   :", ", ".join(f"{k}: {v}" for k, v in status_counts.items()))
    print("By Category :", ", ".join(f"{k}: {v}" for k, v in category_counts.items()))
    print("By Priority :", ", ".join(f"{k}: {v}" for k, v in priority_counts.items()))
    print("=" * 60 + "\n")


def generate_resolution_for_ticket(
    pipeline: RAGPipeline,
    ticket_id: int | None = None,
    db_path: str = DB_PATH,
):
    if ticket_id is None:
        raw_id = input_not_empty("Enter Ticket ID to generate RAG resolution: ", "Ticket ID")
        if not raw_id.isdigit():
            print("Ticket ID must be a number.")
            return
        target_id = int(raw_id)
    else:
        target_id = ticket_id

    tickets = get_all_tickets(db_path)
    target = next((t for t in tickets if int(t["ticket_id"]) == target_id), None)
    if not target:
        print(f"Ticket #{target_id} not found.")
        return

    rag_result = run_rag_on_ticket(
        pipeline=pipeline,
        ticket_id=target["ticket_id"],
        title=target["title"],
        description=target["description"],
        category=target["category"],
        priority=target["priority"],
    )
    print(f"\n--- RAG Resolution for Ticket #{target_id} ({rag_result['status']}) ---")
    print(f"Keywords: {', '.join(rag_result['analysis'].keywords) or 'none'}")
    print(rag_result["resolution"])


def import_kb_cli(
    knowledge_base: list[dict],
    training_data: list[dict],
    metrics: SystemMetrics,
    csv_path: str | None = None,
    replace: bool | None = None,
) -> RAGPipeline:
    target_path = csv_path or input_not_empty("Enter Knowledge Base CSV path: ", "KB CSV path")
    if replace is None:
        replace_choice = input("Replace existing KB? (y/N): ").strip().lower() == "y"
    else:
        replace_choice = replace

    with open(target_path, "rb") as f:
        imported_docs = import_kb_from_csv(f)

    if replace_choice:
        knowledge_base.clear()
        knowledge_base.extend(imported_docs)
    else:
        by_id = {doc["id"]: doc for doc in knowledge_base}
        for doc in imported_docs:
            by_id[doc["id"]] = doc
        knowledge_base.clear()
        knowledge_base.extend(by_id.values())

    print(
        f"Imported {len(imported_docs)} KB articles. "
        f"Total KB count: {len(knowledge_base)} | Training records: {len(training_data)}."
    )
    retriever = KnowledgeRetriever(knowledge_base, training_data=training_data)
    return RAGPipeline(
        retriever=retriever,
        metrics=metrics,
        training_data=training_data,
    )


def export_kb_cli(knowledge_base: list[dict], output_file: str | None = None):
    if not knowledge_base:
        print("Knowledge base is empty.")
        return
    target_file = output_file or (
        input("Enter output CSV filename [knowledge_base_export.csv]: ").strip()
        or "knowledge_base_export.csv"
    )
    csv_data = export_kb_to_csv(knowledge_base)
    with open(target_file, "w", encoding="utf-8") as f:
        f.write(csv_data)
    print(f"Exported {len(knowledge_base)} KB articles to '{target_file}'.")


def change_ticket_status(
    ticket_id: int | None = None,
    new_status: str | None = None,
    db_path: str = DB_PATH,
):
    if ticket_id is None:
        raw_id = input_not_empty("Enter Ticket ID to update: ", "Ticket ID")
        if not raw_id.isdigit():
            print("Ticket ID must be a number.")
            return
        target_id = int(raw_id)
    else:
        target_id = ticket_id

    if not new_status:
        print(f"Available statuses: {', '.join(sorted(VALID_STATUSES))}")
        status_val = input_not_empty("Enter new status: ", "Status")
    else:
        status_val = new_status

    try:
        if update_ticket_status(target_id, status_val, db_path):
            print(f"Ticket #{target_id} updated to '{status_val}'.")
        else:
            print(f"Ticket #{target_id} not found.")
    except ValueError as exc:
        print(exc)


def remove_ticket_cli(
    ticket_id: int | None = None,
    force: bool = False,
    db_path: str = DB_PATH,
):
    if ticket_id is None:
        raw_id = input_not_empty("Enter Ticket ID to delete: ", "Ticket ID")
        if not raw_id.isdigit():
            print("Ticket ID must be a number.")
            return
        target_id = int(raw_id)
    else:
        target_id = ticket_id

    if not force:
        confirm = (
            input(f"Are you sure you want to delete Ticket #{target_id}? (y/N): ")
            .strip()
            .lower()
        )
        if confirm != "y":
            print("Deletion cancelled.")
            return

    if delete_ticket(target_id, db_path):
        print(f"Ticket #{target_id} deleted.")
    else:
        print(f"Ticket #{target_id} not found.")


def export_tickets_to_csv(
    pipeline: RAGPipeline,
    output_file: str | None = None,
    include_rag: bool | None = None,
    db_path: str = DB_PATH,
):
    tickets = get_all_tickets(db_path)
    if not tickets:
        print("No tickets available to export.")
        return

    target_file = output_file or (
        input("Enter output CSV filename [support_tickets_export.csv]: ").strip()
        or "support_tickets_export.csv"
    )
    if include_rag is None:
        should_include_rag = (
            input("Include RAG resolutions in export? (Y/n): ").strip().lower() != "n"
        )
    else:
        should_include_rag = include_rag

    if should_include_rag:
        enriched = []
        for t in tickets:
            rag_info = run_rag_on_ticket(
                pipeline=pipeline,
                ticket_id=t["ticket_id"],
                title=t["title"],
                description=t["description"],
                category=t["category"],
                priority=t["priority"],
            )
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

    with open(target_file, "w", encoding="utf-8") as f:
        f.write(csv_payload)
    print(f"Exported {len(tickets)} tickets to '{target_file}'.")


def print_menu(kb_count: int, training_count: int, db_path: str = DB_PATH):
    stats = get_ticket_stats(db_path)
    print("\n" + "=" * 72)
    print("Support Pilot - AI Ticket Classifier & RAG Resolution CLI")
    print(
        f"Total: {stats['total']} | Open: {stats['open']} | "
        f"In Progress: {stats['in_progress']} | Resolved: {stats['resolved']} | "
        f"Active P1: {stats['critical_active']} | KB Docs: {kb_count} | "
        f"Training: {training_count}"
    )
    print("=" * 72)
    print("1.  Submit a ticket (Classify + RAG)")
    print("2.  Submit tickets from CSV")
    print("3.  View all tickets")
    print("4.  Search / Filter tickets (Status, Priority, Keyword)")
    print("5.  View ticket analytics summary")
    print("6.  Update ticket status")
    print("7.  Delete a ticket")
    print("8.  Generate RAG resolution for a ticket")
    print("9.  Import Knowledge Base from CSV")
    print("10. Export Knowledge Base to CSV")
    print("11. Export tickets to CSV")
    print("12. View resolved tickets (24h / 48h / 7d)")
    print("13. Quit")
    print("=" * 72)


def run_interactive_menu(
    model_path: str = MODEL_PATH,
    kb_path: str = KB_FILE_PATH,
    training_data_path: str = TRAINING_DATA_PATH,
    db_path: str = DB_PATH,
):
    model = load_model(model_path)
    knowledge_base, training_data, metrics, pipeline = build_rag_pipeline(
        kb_path, training_data_path=training_data_path
    )

    while True:
        print_menu(len(knowledge_base), len(training_data), db_path=db_path)
        choice = input("Enter your choice (1-13): ").strip()
        if choice == "1":
            submit_ticket(model, pipeline, db_path=db_path)
        elif choice == "2":
            submit_tickets_from_csv(model, pipeline, db_path=db_path)
        elif choice == "3":
            view_tickets(pipeline, db_path=db_path)
        elif choice == "4":
            status_opts = "/".join(["All"] + sorted(VALID_STATUSES))
            status = input(f"Filter by status ({status_opts}) [All]: ").strip() or "All"
            priority = (
                input("Filter by priority (All/Low/Medium/High/Critical) [All]: ").strip()
                or "All"
            )
            query = input("Search keyword (leave blank for none): ").strip()
            view_tickets(
                pipeline,
                status_filter=status,
                priority_filter=priority,
                search_query=query,
                db_path=db_path,
            )
        elif choice == "5":
            show_analytics(db_path=db_path)
        elif choice == "6":
            change_ticket_status(db_path=db_path)
        elif choice == "7":
            remove_ticket_cli(db_path=db_path)
        elif choice == "8":
            generate_resolution_for_ticket(pipeline, db_path=db_path)
        elif choice == "9":
            try:
                pipeline = import_kb_cli(knowledge_base, training_data, metrics)
            except Exception as exc:
                print(f"Error importing KB CSV: {exc}")
        elif choice == "10":
            export_kb_cli(knowledge_base)
        elif choice == "11":
            export_tickets_to_csv(pipeline, db_path=db_path)
        elif choice == "12":
            view_recently_resolved_tickets(pipeline, db_path=db_path)
        elif choice == "13":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1-13.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Support Pilot - AI Ticket Classifier & RAG Resolution CLI"
    )
    parser.add_argument(
        "--db",
        default=DB_PATH,
        help=f"Path to SQLite database (default: {DB_PATH})",
    )
    parser.add_argument(
        "--model",
        default=MODEL_PATH,
        help=f"Path to trained classifier model (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--kb",
        default=KB_FILE_PATH,
        help=f"Path to initial knowledge base JSON (default: {KB_FILE_PATH})",
    )
    parser.add_argument(
        "--training-data",
        default=TRAINING_DATA_PATH,
        help=f"Path to AI training data JSON (default: {TRAINING_DATA_PATH})",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available CLI commands")

    submit_p = subparsers.add_parser("submit", help="Submit a single ticket (Classify + RAG)")
    submit_p.add_argument("--name", help="Employee name")
    submit_p.add_argument("--email", help="Employee email")
    submit_p.add_argument("--department", help="Employee department")
    submit_p.add_argument("--title", help="Issue title")
    submit_p.add_argument("--description", help="Issue description")

    csv_p = subparsers.add_parser("submit-csv", help="Submit tickets from a CSV file")
    csv_p.add_argument("csv_file", nargs="?", help="Path to CSV file (default: employee_data.csv)")

    list_p = subparsers.add_parser("list", help="View, search, or filter tickets")
    list_p.add_argument(
        "--status",
        default="All",
        choices=["All"] + sorted(VALID_STATUSES),
        help="Filter by ticket status",
    )
    list_p.add_argument(
        "--priority",
        default="All",
        choices=["All", "Low", "Medium", "High", "Critical"],
        help="Filter by ticket priority",
    )
    list_p.add_argument("--query", default="", help="Search keyword")
    list_p.add_argument(
        "--resolved-within",
        choices=["24h", "48h", "7d"],
        help="View tickets resolved within 24h, 48h, or 7d",
    )

    resolved_p = subparsers.add_parser(
        "resolved", help="View tickets resolved in the last 24h, 48h, or 7d"
    )
    resolved_p.add_argument(
        "window",
        nargs="?",
        default="24h",
        choices=["24h", "48h", "7d"],
        help="Time window: 24h, 48h, or 7d (default: 24h)",
    )

    subparsers.add_parser("analytics", help="Display ticket analytics summary")

    status_p = subparsers.add_parser("status", help="Update a ticket's status")
    status_p.add_argument("ticket_id", type=int, help="Ticket ID")
    status_p.add_argument("new_status", choices=sorted(VALID_STATUSES), help="New ticket status")

    delete_p = subparsers.add_parser("delete", help="Delete a ticket by ID")
    delete_p.add_argument("ticket_id", type=int, help="Ticket ID")
    delete_p.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")

    resolve_p = subparsers.add_parser("resolve", help="Generate RAG resolution for a ticket")
    resolve_p.add_argument("ticket_id", type=int, help="Ticket ID")

    import_kb_p = subparsers.add_parser("import-kb", help="Import Knowledge Base from CSV")
    import_kb_p.add_argument("csv_path", help="Path to KB CSV file")
    import_kb_p.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing KB instead of merging by ID",
    )

    export_kb_p = subparsers.add_parser("export-kb", help="Export Knowledge Base to CSV")
    export_kb_p.add_argument("-o", "--output", help="Output CSV filename")

    export_t_p = subparsers.add_parser("export-tickets", help="Export tickets to CSV")
    export_t_p.add_argument("-o", "--output", help="Output CSV filename")
    export_t_p.add_argument(
        "--no-rag",
        action="store_true",
        help="Exclude RAG resolutions from the exported CSV",
    )

    subparsers.add_parser("menu", help="Launch interactive menu")

    return parser


def main(argv: list[str] | None = None):
    raw_args = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(raw_args)

    initialize_database(args.db)

    if not raw_args or args.command is None or args.command == "menu":
        run_interactive_menu(
            model_path=args.model,
            kb_path=args.kb,
            training_data_path=args.training_data,
            db_path=args.db,
        )
        return

    if args.command == "analytics":
        show_analytics(db_path=args.db)
        return

    if args.command == "status":
        change_ticket_status(ticket_id=args.ticket_id, new_status=args.new_status, db_path=args.db)
        return

    if args.command == "delete":
        remove_ticket_cli(ticket_id=args.ticket_id, force=args.yes, db_path=args.db)
        return

    if args.command == "submit":
        model = load_model(args.model)
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        submit_ticket(
            model,
            pipeline,
            employee_name=args.name,
            email=args.email,
            department=args.department,
            title=args.title,
            description=args.description,
            db_path=args.db,
        )
    elif args.command == "submit-csv":
        model = load_model(args.model)
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        submit_tickets_from_csv(model, pipeline, csv_file=args.csv_file, db_path=args.db)
    elif args.command == "list":
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        view_tickets(
            pipeline,
            status_filter=args.status,
            priority_filter=args.priority,
            search_query=args.query,
            resolved_within=args.resolved_within,
            db_path=args.db,
        )
    elif args.command == "resolved":
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        view_recently_resolved_tickets(pipeline, window_key=args.window, db_path=args.db)
    elif args.command == "resolve":
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        generate_resolution_for_ticket(pipeline, ticket_id=args.ticket_id, db_path=args.db)
    elif args.command == "import-kb":
        knowledge_base, training_data, metrics, _ = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        try:
            import_kb_cli(
                knowledge_base,
                training_data,
                metrics,
                csv_path=args.csv_path,
                replace=args.replace,
            )
        except Exception as exc:
            print(f"Error importing KB CSV: {exc}")
    elif args.command == "export-kb":
        knowledge_base, _, _, _ = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        export_kb_cli(knowledge_base, output_file=args.output)
    elif args.command == "export-tickets":
        _, _, _, pipeline = build_rag_pipeline(
            args.kb, training_data_path=args.training_data
        )
        export_tickets_to_csv(
            pipeline,
            output_file=args.output,
            include_rag=not args.no_rag,
            db_path=args.db,
        )


if __name__ == "__main__":
    main()