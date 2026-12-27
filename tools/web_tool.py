"""Web search tool using DuckDuckGo (no API key needed) with clear source attribution."""
import json
import os
from langchain_core.tools import tool


def search_web_sources(query: str, max_results: int = 4) -> dict:
    """Search the web and return structured results with titles, URLs, and snippets."""
    query = (query or "").strip()
    if not query:
        return {"source_type": "web", "query": query, "error": "Empty search query.", "results": []}

    # Optional Tavily support if user provides a key
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            import urllib.request

            payload = json.dumps(
                {"api_key": tavily_key, "query": query, "max_results": max_results}
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("content", "")[:400],
                }
                for item in data.get("results", [])[:max_results]
            ]
            return {"source_type": "web", "provider": "tavily", "query": query, "results": results}
        except Exception:
            pass  # Fall back to DuckDuckGo

    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("href") or r.get("url", ""),
                "snippet": (r.get("body") or r.get("snippet") or "")[:400],
            }
            for r in raw
        ]
        return {"source_type": "web", "provider": "duckduckgo", "query": query, "results": results}
    except Exception as exc:
        return {
            "source_type": "web",
            "provider": "duckduckgo",
            "query": query,
            "error": f"Web search failed: {exc}",
            "results": [],
        }


@tool
def web_search(query: str) -> str:
    """Search the live web for recent or external HTTP standards updates, browser support, cloud/CDN behaviors, or RFC revisions (e.g. RFC 9110). Returns titles, URLs, and snippets."""
    result = search_web_sources(query, max_results=4)
    return json.dumps(result, ensure_ascii=False)
