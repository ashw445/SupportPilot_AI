import re
from config import TICKET_KEYWORDS
from models.schemas import Ticket, TicketAnalysis

def analyze_ticket(
    ticket: Ticket,
    keywords_list: list[str] | None = None,
) -> TicketAnalysis:
    keywords_pool = TICKET_KEYWORDS if keywords_list is None else keywords_list
    normalized_query = " ".join(f"{ticket.title} {ticket.description}".lower().split())

    matched_keywords = [
        kw
        for kw in keywords_pool
        if re.search(rf"\b{re.escape(kw.lower())}\b", normalized_query)
    ]

    return TicketAnalysis(
        ticket_id=ticket.id,
        category=ticket.category,
        priority=ticket.priority,
        keywords=matched_keywords,
        query=normalized_query,
    )