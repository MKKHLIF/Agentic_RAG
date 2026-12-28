"""Architecture 1 — Single Agent (LangGraph).

One main LLM agent dynamically selects and combines up to three tools:
- doc_search (reused RFC 6585/7538/7725 retriever)
- sql_query  (read-only SQLite HTTP incident logs)
- web_search (live external web info with URLs)

Includes input guardrails, conversational memory (MemorySaver), a lightweight
reflection check with query reformulation, and strict iteration limits.
"""
import json
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agents.utils import dedupe_sources, extract_sources_from_tool_payload, parse_json_object
from guardrails import check_user_input
from llm import MetricsCallbackHandler, RunMetrics, get_llm, get_max_iterations
from tools.doc_tool import doc_search
from tools.sql_tool import get_db_schema, sql_query
from tools.web_tool import web_search


class SingleAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    draft: str
    sources: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    iteration: int
    max_iterations: int
    blocked: bool
    docs_only: bool
    needs_retry: bool
    reflection_note: str


_MEMORY = MemorySaver()


def _system_prompt(docs_only: bool) -> str:
    base = (
        "You are an HTTP status codes assistant. Use the available tools dynamically to answer "
        "accurately and cite your sources (RFC filename + page, SQL query summary, or web URLs). "
        "Never invent numbers or citations. If the sources do not contain the answer, say clearly "
        "that you do not have enough verified information.\n"
    )
    if docs_only:
        return base + "Mode: DOCS ONLY. You may only call `doc_search` on the local RFC corpus."
    return (
        base
        + "Available tools:\n"
        + "- `doc_search`: local RFC 6585 (428, 429, 431, 511), RFC 7538 (308), RFC 7725 (451).\n"
        + "- `sql_query`: read-only SQLite database `http_metrics.db` for incident counts, latencies, services, teams, SLAs.\n"
        + f"{get_db_schema()}"
        + "- `web_search`: external or recent info (e.g., RFC 9110 updates, browser/CDN support, Cloudflare/Nginx behavior).\n"
        + "For complex questions, call multiple tools and combine their results."
    )


def _build_graph(llm, docs_only: bool = False):
    tools = [doc_search] if docs_only else [doc_search, sql_query, web_search]
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    def guardrail_in(state: SingleAgentState):
        guard = check_user_input(state["question"])
        if not guard.allowed:
            return {
                "blocked": True,
                "draft": guard.reason,
                "sources": [],
                "trace": state["trace"]
                + [{"agent": "guardrail_in", "action": guard.category, "observation": guard.reason}],
                "messages": [AIMessage(content=guard.reason)],
            }
        return {
            "blocked": False,
            "trace": state["trace"] + [{"agent": "guardrail_in", "action": "pass", "observation": "Input allowed"}],
        }

    def agent_node(state: SingleAgentState):
        sys_msg = SystemMessage(content=_system_prompt(state["docs_only"]))
        convo = [sys_msg] + list(state["messages"])
        if state.get("reflection_note"):
            convo.append(
                HumanMessage(
                    content=(
                        f"Reflection feedback from previous attempt: {state['reflection_note']}\n"
                        "Please reformulate your tool query or gather the missing evidence before answering."
                    )
                )
            )
        reply = llm_with_tools.invoke(convo)
        tool_calls = getattr(reply, "tool_calls", None) or []
        action = f"tools={[tc['name'] for tc in tool_calls]}" if tool_calls else "draft_answer"
        return {
            "messages": [reply],
            "draft": "" if tool_calls else (reply.content or "").strip(),
            "needs_retry": False,
            "reflection_note": "",
            "iteration": state["iteration"] + (1 if tool_calls else 0),
            "trace": state["trace"] + [{"agent": "single_agent", "action": action, "observation": (reply.content or "")[:240]}],
        }

    def tool_node(state: SingleAgentState):
        last_msg = state["messages"][-1]
        tool_messages = []
        new_sources = list(state["sources"])
        new_trace = list(state["trace"])
        for tc in getattr(last_msg, "tool_calls", []) or []:
            name = tc["name"]
            args = tc.get("args", {})
            fn = tools_by_name.get(name)
            if fn is None:
                raw = json.dumps({"error": f"Tool '{name}' is not allowed in this mode."})
                new_trace.append({"agent": "tool", "action": name, "observation": raw})
            else:
                try:
                    raw = fn.invoke(args)
                    payload = json.loads(raw) if isinstance(raw, str) else raw
                    if isinstance(payload, dict):
                        new_sources.extend(extract_sources_from_tool_payload(payload))
                        obs = (
                            f"error={payload['error']}"
                            if payload.get("error")
                            else f"ok (results={len(payload.get('passages', payload.get('rows', payload.get('results', []))))})"
                        )
                    else:
                        obs = "ok"
                except Exception as exc:
                    raw = json.dumps({"error": str(exc)})
                    obs = f"exception={exc}"
                new_trace.append({"agent": "tool", "action": f"{name}({args})", "observation": obs})
            tool_messages.append(ToolMessage(content=str(raw), tool_call_id=tc["id"]))
