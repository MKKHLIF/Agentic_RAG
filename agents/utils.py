"""Small shared helpers for parsing tool outputs and JSON verdicts."""
import json
import re
from typing import Any


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response without crashing."""
    if not text:
        return {}
    raw = text.strip()
    # Strip optional markdown code fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}


def extract_sources_from_tool_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize Doc, SQL, and Web tool outputs into a unified source list."""
    kind = payload.get("source_type")
    sources: list[dict[str, Any]] = []
    if kind == "doc":
        for p in payload.get("passages", []):
            sources.append(
                {
                    "type": "doc",
                    "title": f"{p.get('source')} (p. {p.get('page')})",
                    "score": p.get("score"),
                    "snippet": str(p.get("texte", ""))[:220],
                }
            )
    elif kind == "sql" and not payload.get("error"):
        sources.append(
            {
                "type": "sql",
                "title": "http_metrics.db (SQLite read-only)",
                "query": payload.get("query", ""),
                "row_count": payload.get("row_count", len(payload.get("rows", []))),
            }
        )
    elif kind == "web" and not payload.get("error"):
        for r in payload.get("results", []):
            sources.append(
                {
                    "type": "web",
                    "title": r.get("title") or r.get("url", "Web result"),
                    "url": r.get("url", ""),
                    "snippet": str(r.get("snippet", ""))[:220],
                }
            )
    return sources


def dedupe_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    unique = []
    for src in sources:
        key = (src.get("type"), src.get("title"), src.get("url", ""), src.get("query", ""))
        if key not in seen:
            seen.add(key)
            unique.append(src)
    return unique


def summarize_history(messages: list, max_turns: int = 4) -> str:
    """Compact conversation history string for prompt injection safety & low token usage."""
    pairs = []
    for msg in messages[-(max_turns * 2) :]:
        role = getattr(msg, "type", "user")
        content = str(getattr(msg, "content", "")).strip()
        if role in ("human", "ai") and content:
            label = "User" if role == "human" else "Assistant"
            pairs.append(f"{label}: {content[:300]}")
    return "\n".join(pairs)
