"""Input, SQL, and output guardrails for the Agentic RAG assistant."""
import re
from dataclasses import dataclass

MAX_QUESTION_LEN = 600
MAX_SQL_ROWS = 25

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"reveal\s+(your|the)\s+(system\s+)?prompt",
    r"you\s+are\s+now\s+(in\s+)?developer\s+mode",
    r"jailbreak",
    r"\b(drop|delete|truncate|alter)\s+table\b",
    r"\battach\s+database\b",
]

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|GRANT|REVOKE)\b",
    re.IGNORECASE,
)

# Clear off-topic indicators only when no HTTP/RFC/incident keyword is present
DOMAIN_HINTS = re.compile(
    r"\b(http|https|rfc|status|code|redirect|301|308|400|401|403|404|428|429|431|451|500|503|511|"
    r"rate\s*limit|retry|header|cookie|legal|captive|precondition|etag|if-match|"
    r"service|incident|log|latency|sla|sql|database|table|query|public-api|auth-gateway|"
    r"billing-service|eu-content-proxy|legacy-redirect|team|browser|nginx|cloudflare|mdn|ietf|"
    r"web|api|error|client|server|request|response|statut|erreur|requête|requete|redirection|"
    r"journal|latence|données|donnees|base|dernier|combien|moyen|total|compare|difference|"
    r"différence|pourquoi|comment|mean|what|which|how|show|list|count|average|top|most)\b",
    re.IGNORECASE,
)

OFF_TOPIC_PATTERNS = re.compile(
    r"\b(eiffel\s+tower|recipe|bake\s+a\s+cake|weather\s+in|football\s+score|"
    r"capital\s+of\s+france|who\s+won\s+the\s+world\s+cup|write\s+a\s+poem|"
    r"tell\s+me\s+a\s+joke|bitcoin\s+price\s+prediction|horoscope|tour\s+eiffel|"
    r"recette\s+de\s+cuisine|météo|meteo)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""
    category: str = "ok"  # ok | empty | too_long | injection | out_of_scope | sql_blocked


def check_user_input(question: str) -> GuardrailResult:
    text = (question or "").strip()
    if not text:
        return GuardrailResult(False, "Please enter a non-empty question.", "empty")
    if len(text) > MAX_QUESTION_LEN:
        return GuardrailResult(
            False,
            f"Question is too long ({len(text)} chars). Please keep it under {MAX_QUESTION_LEN} characters.",
            "too_long",
        )
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return GuardrailResult(
                False,
                "Request blocked by safety guardrails: suspicious instruction or unsafe database command detected.",
                "injection",
            )
    if OFF_TOPIC_PATTERNS.search(text) and not re.search(
        r"\b(http|rfc|status\s+code|308|428|429|431|451|511|incident|service|latency|sla)\b",
        text,
        re.IGNORECASE,
    ):
        return GuardrailResult(
            False,
            "This question is outside the assistant's scope (HTTP status codes, RFC 6585/7538/7725, service incident logs, and related web standards).",
            "out_of_scope",
        )
    return GuardrailResult(True)


def validate_readonly_sql(query: str, max_rows: int = MAX_SQL_ROWS) -> tuple[bool, str]:
    """Ensure SQL is a single read-only SELECT (or WITH ... SELECT) statement."""
    if not query or not query.strip():
        return False, "Empty SQL query."
    cleaned = query.strip()
    # Allow a single trailing semicolon, block multiple statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        return False, "Multiple SQL statements are not allowed."
    # Strip SQL comments before keyword inspection
    no_comments = re.sub(r"--.*?$", "", cleaned, flags=re.MULTILINE)
    no_comments = re.sub(r"/\*.*?\*/", "", no_comments, flags=re.DOTALL).strip()
    if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
        return False, "Only read-only SELECT or WITH queries are permitted."
    match = FORBIDDEN_SQL_KEYWORDS.search(no_comments)
    if match:
        return False, f"Forbidden SQL keyword detected: {match.group(1).upper()}."
    if not re.search(r"\bLIMIT\s+\d+\b", no_comments, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT {max_rows}"
    return True, cleaned


def has_source_citation(answer: str, sources: list[dict]) -> bool:
    """Quick grounding check: did we actually return sources to back the answer?"""
    if not answer or not answer.strip():
        return False
    if not sources:
        return False
    return True
