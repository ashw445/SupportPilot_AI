import io
import pandas as pd

REQUIRED_KB_COLUMNS = {"id", "title", "content"}


def import_kb_from_csv(file_stream) -> list[dict]:
    """Reads a KB CSV file stream via pandas and returns normalized KB articles."""
    df = pd.read_csv(file_stream, dtype=str).fillna("")
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing = REQUIRED_KB_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required KB CSV columns: {', '.join(sorted(missing))}")

    records: list[dict] = []
    for _, row in df.iterrows():
        doc_id = str(row["id"]).strip()
        title = str(row["title"]).strip()
        content = str(row["content"]).strip()
        category = str(row.get("category", "")).strip() or "General"

        if doc_id and title and content:
            records.append(
                {
                    "id": doc_id,
                    "title": title,
                    "category": category,
                    "content": content,
                }
            )
    return records


def import_training_data_from_csv(file_stream) -> list[dict]:
    """Reads a training data CSV file stream via pandas and returns normalized records."""
    df = pd.read_csv(file_stream, dtype=str).fillna("")
    df.columns = [str(col).strip().lower() for col in df.columns]

    if not {"title", "description"}.issubset(df.columns) and "text" not in df.columns:
        raise ValueError(
            "Training CSV must include 'title' and 'description' (or 'text') columns."
        )

    records: list[dict] = []
    for idx, row in df.iterrows():
        title = str(row.get("title", "")).strip()
        description = str(row.get("description") or row.get("text") or "").strip()
        if not description:
            continue

        records.append(
            {
                "id": str(row.get("id") or f"TRAIN-{idx + 1}").strip(),
                "title": title or f"Training Ticket #{idx + 1}",
                "description": description,
                "category": str(row.get("category", "")).strip() or "General",
                "priority": str(row.get("priority", "")).strip() or "Medium",
                "resolution": str(
                    row.get("resolution") or row.get("solution") or ""
                ).strip(),
            }
        )
    return records


def export_kb_to_csv(documents: list[dict]) -> str:
    """Exports KB articles to a CSV string via pandas."""
    df = pd.DataFrame(documents, columns=["id", "title", "category", "content"])
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def export_enriched_tickets_to_csv(enriched_rows: list[dict]) -> str:
    """Exports tickets along with RAG analysis, matched KB docs, and resolutions via pandas."""
    df = pd.DataFrame(enriched_rows)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()