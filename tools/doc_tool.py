"""Document retrieval tool wrapping the reused mini-rag RFC index."""
import json
from langchain_core.tools import tool

from rag_retriever import DEFAULT_K, SCORE_THRESHOLD, get_rfc_index


def search_rfc_docs(query: str, k: int = DEFAULT_K) -> dict:
    """Run vector search over rfc6585.pdf, rfc7538.pdf, and rfc7725.pdf."""
    try:
        index = get_rfc_index()
        passages = index.search(query, k=k)
        best_score = max((p["score"] for p in passages), default=0.0)
        return {
            "source_type": "doc",
            "query": query,
            "best_score": best_score,
            "above_threshold": best_score >= SCORE_THRESHOLD,
            "passages": passages,
        }
    except Exception as exc:
        return {
            "source_type": "doc",
            "query": query,
            "error": str(exc),
            "passages": [],
            "above_threshold": False,
        }


@tool
def doc_search(query: str) -> str:
    """Search the local RFC corpus (RFC 6585, RFC 7538, RFC 7725) for HTTP status code definitions, semantics, headers, and security notes."""
    result = search_rfc_docs(query, k=DEFAULT_K)
    return json.dumps(result, ensure_ascii=False)
