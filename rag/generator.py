import re

from config import SYSTEM_PROMPT
from models.schemas import RetrievedDocument, Ticket

_NUMBERED_STEP_RE = re.compile(r"^\d+\.\s*(.+)$")


def build_context(results: list[RetrievedDocument]) -> str:
    if not results:
        return ""

    blocks: list[str] = []
    for doc in results:
        blocks.append(
            "\n".join(
                [
                    "Knowledge Base / Training Article:",
                    f"ID: {doc.id}",
                    f"Title: {doc.title}",
                    f"Category: {doc.category}",
                    f"Relevance: {doc.score:.2f}",
                    doc.content.strip(),
                    "-" * 40,
                ]
            )
        )
    return "\n".join(blocks)


def build_training_examples_block(training_examples: list[dict] | None) -> str:
    if not training_examples:
        return ""

    formatted = []
    for i, ex in enumerate(training_examples[:5], start=1):
        title = ex.get("title") or ex.get("subject") or f"Example {i}"
        desc = ex.get("description") or ex.get("text") or ""
        cat = ex.get("category") or "General"
        prio = ex.get("priority") or "Medium"
        res = ex.get("resolution") or ex.get("solution") or ""
        formatted.append(
            f"Example {i}:\n"
            f"  Title: {title}\n"
            f"  Category/Priority: {cat} / {prio}\n"
            f"  Description: {desc}\n"
            f"  Resolution: {res}"
        )
    return "\n\n".join(formatted)


def create_llm_prompt(
    ticket: Ticket,
    context: str,
    training_examples: list[dict] | None = None,
) -> str:
    examples_section = build_training_examples_block(training_examples)
    training_block = (
        f"\nHISTORICAL TRAINING EXAMPLES:\n{examples_section}\n"
        if examples_section
        else ""
    )

    return f"""SYSTEM:
{SYSTEM_PROMPT}

TICKET:
ID: {ticket.id}
Title: {ticket.title}
Description: {ticket.description.strip()}
Category: {ticket.category}
Priority: {ticket.priority}
{training_block}
KNOWLEDGE BASE & RETRIEVED REFERENCES:
{context}

INSTRUCTIONS:
1. Use the knowledge base and historical training examples as your primary sources.
2. Do not invent company-specific policies.
3. Provide numbered troubleshooting steps with source citations (e.g., Source: KB001 – VPN Troubleshooting Guide).
4. Explain the likely cause when possible.
5. If there is not enough information, clearly state that additional investigation is required.
6. Keep the response concise and suitable for a support agent.
"""


def generate_resolution(
    ticket: Ticket,
    retrieved_docs: list[RetrievedDocument],
    llm_client=None,
    training_examples: list[dict] | None = None,
) -> dict:
    if not retrieved_docs and not training_examples:
        return {
            "status": "INSUFFICIENT_KNOWLEDGE",
            "resolution": (
                "No sufficiently relevant knowledge-base articles or training examples were found. "
                "Additional investigation or escalation to a specialist is required."
            ),
            "prompt": None,
        }

    context = build_context(retrieved_docs)
    prompt = create_llm_prompt(ticket, context, training_examples=training_examples)

    if callable(llm_client):
        return {
            "status": "GENERATED_BY_LLM",
            "resolution": llm_client(prompt),
            "prompt": prompt,
        }

    steps: list[str] = ["Recommended Resolution:"]
    step_num = 1

    for doc in retrieved_docs:
        source_label = f"{doc.id} – {doc.title}"
        lines = [line.strip() for line in doc.content.splitlines() if line.strip()]
        numbered_matches = [
            match.group(1).strip()
            for line in lines
            if (match := _NUMBERED_STEP_RE.match(line)) is not None
        ]

        if numbered_matches:
            for cleaned in numbered_matches:
                steps.append(f"{step_num}. {cleaned}\n   Source: {source_label}")
                step_num += 1
        else:
            for line in lines:
                if not line.lower().startswith("step-by-step"):
                    steps.append(f"{step_num}. {line}\n   Source: {source_label}")
                    step_num += 1

    if not retrieved_docs and training_examples:
        for ex in training_examples[:3]:
            res = str(
                ex.get("resolution") or ex.get("solution") or ex.get("description") or ""
            ).strip()
            title = str(ex.get("title") or "Historical Ticket").strip()
            if res:
                steps.append(f"{step_num}. {res}\n   Source: Training Data – {title}")
                step_num += 1

    steps.append(
        f"{step_num}. If the issue persists, test from another network to isolate "
        "whether the corporate network is causing the failure.\n   Source: Escalation Guideline"
    )

    return {
        "status": "GENERATED_MOCK",
        "resolution": "\n".join(steps),
        "prompt": prompt,
    }