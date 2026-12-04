import os
from pathlib import Path
from typing import FrozenSet

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = Path(os.getenv("IT_SUPPORT_DATA_DIR", BASE_DIR / "data"))
KB_FILE_PATH: Path = Path(os.getenv("IT_SUPPORT_KB_PATH", DATA_DIR / "knowledge_base.json"))
LOG_DIR: Path = Path(os.getenv("IT_SUPPORT_LOG_DIR", BASE_DIR / "logs"))

# ---------------------------------------------------------------------------
# Retrieval & Chunking Parameters
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = int(os.getenv("RAG_TOP_K", 3))
MAX_TOP_K: int = 10
MIN_RELEVANCE: float = float(os.getenv("RAG_MIN_RELEVANCE", 0.20))

CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 64

# ---------------------------------------------------------------------------
# LLM & Generation Settings
# ---------------------------------------------------------------------------
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")
LLM_TEMPERATURE: float = 0.0  # Keep deterministic to prevent policy hallucination
MAX_CONTEXT_TOKENS: int = 4096

# ---------------------------------------------------------------------------
# Ticket Routing & Intent Classification Keywords
# ---------------------------------------------------------------------------
TICKET_KEYWORDS: FrozenSet[str] = frozenset({
    # Network & Connectivity
    "vpn",
    "network",
    "firewall",
    "connection",
    "timeout",
    "dns",
    "wifi",
    "proxy",
    "latency",
    "bandwidth",
    "ethernet",
    "ip address",
    # Identity, Access & Security
    "authentication",
    "password",
    "login",
    "mfa",
    "2fa",
    "sso",
    "locked out",
    "permissions",
    "access denied",
    "certificate",
    "token",
    # Software & Applications
    "email",
    "outlook",
    "teams",
    "slack",
    "license",
    "install",
    "update",
    "sync",
    # System Stability & Hardware
    "freeze",
    "freezing",
    "crash",
    "failure",
    "blue screen",
    "bsod",
    "slow",
    "reboot",
    "disk space",
    "printer",
})

ESCALATION_KEYWORDS: FrozenSet[str] = frozenset({
    "security breach",
    "phishing",
    "ransomware",
    "stolen laptop",
    "data leak",
    "outage",
    "production down",
})

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------
SYSTEM_PROMPT: str = (
    "You are an enterprise IT support assistant. "
    "Answer user questions using ONLY the supplied knowledge-base context. "
    "Do not invent company-specific policies, internal URLs, or troubleshooting steps.\n\n"
    "Rules:\n"
    "1. Cite the relevant KB article ID or title when providing instructions.\n"
    "2. Keep troubleshooting steps numbered, concise, and actionable.\n"
    "3. If the supplied context does not contain the answer, explicitly state: "
    "'I do not have enough information in the knowledge base to resolve this.' "
    "and recommend opening a support ticket.\n"
    "4. Never speculate or rely on general external assumptions for internal systems."
)

USER_PROMPT_TEMPLATE: str = (
    "Knowledge Base Context:\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n\n"
    "User Issue: {query}\n\n"
    "Provide a clear, step-by-step response based strictly on the context above:"
)


# ---------------------------------------------------------------------------
# Configuration Validation
# ---------------------------------------------------------------------------
def validate_config(require_kb_file: bool = True) -> None:
    """Validates configuration boundaries and required file paths on startup."""
    if not (0.0 <= MIN_RELEVANCE <= 1.0):
        raise ValueError(f"MIN_RELEVANCE must be between 0.0 and 1.0, got {MIN_RELEVANCE}")

    if not (1 <= DEFAULT_TOP_K <= MAX_TOP_K):
        raise ValueError(f"DEFAULT_TOP_K must be between 1 and {MAX_TOP_K}, got {DEFAULT_TOP_K}")

    if require_kb_file and not KB_FILE_PATH.exists():
        raise FileNotFoundError(f"Knowledge base file not found at: {KB_FILE_PATH}")