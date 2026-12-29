"""Architecture 2 — Multi-Agent Orchestrator (LangGraph).

Coordinator delegates tasks dynamically to specialized agents:
- doc_agent      : Local RFC 6585 / 7538 / 7725 retriever
- sql_agent      : Natural-language -> read-only SQLite query over http_metrics.db
- web_agent      : Live web search (DuckDuckGo / optional Tavily) with URLs
- verifier_agent : [EXTRA BONUS AGENT +2] Independent critic/verifier that checks
                   grounding, numeric accuracy vs SQL, citations, and triggers a
                   reformulation/retry loop when evidence is weak or missing.

Includes input guardrails, conversational memory (MemorySaver), iteration limits,
and full step-by-step traceability.
"""
import json
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agents.utils import (
    dedupe_sources,
    extract_sources_from_tool_payload,
    parse_json_object,
    summarize_history,
)
from guardrails import check_user_input
from llm import MetricsCallbackHandler, RunMetrics, get_llm, get_max_iterations
from tools.doc_tool import search_rfc_docs
from tools.sql_tool import get_db_schema, run_readonly_sql
from tools.web_tool import search_web_sources


class MultiAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    plan: list[str]
    pending_agents: list[str]
    sub_queries: dict[str, str]
    findings: dict[str, str]
    sources: list[dict[str, Any]]
    draft: str
    verifier_feedback: str
    approved: bool
    iteration: int
    max_iterations: int
    blocked: bool
    trace: list[dict[str, Any]]


_MEMORY = MemorySaver()


def _build_multi_graph(llm):
    def guardrail_in(state: MultiAgentState):
        guard = check_user_input(state["question"])
        if not guard.allowed:
            return {
                "blocked": True,
                "approved": True,
                "draft": guard.reason,
                "sources": [],
                "messages": [AIMessage(content=guard.reason)],
                "trace": state["trace"]
                + [{"agent": "guardrail_in", "action": guard.category, "observation": guard.reason}],
            }
        return {
            "blocked": False,
            "trace": state["trace"] + [{"agent": "guardrail_in", "action": "pass", "observation": "Input allowed"}],
        }

    def orchestrator_node(state: MultiAgentState):
        history = summarize_history(state["messages"][:-1])
        feedback = state.get("verifier_feedback", "")
        prompt = (
            "You are the Orchestrator of a multi-agent HTTP status codes assistant.\n"
            "Available specialist agents:\n"
            "- doc_agent: local RFC 6585 (428, 429, 431, 511), RFC 7538 (308), RFC 7725 (451).\n"
            "- sql_agent: read-only SQLite database http_metrics.db (tables: status_codes, services, incident_logs).\n"
            "- web_agent: live web search for recent/external updates (RFC 9110, MDN, browsers, CDNs, Nginx/Cloudflare).\n\n"
            f"Conversation history:\n{history or '(none)'}\n\n"
            f"Current question: {state['question']}\n"
            f"Previous findings keys: {list(state['findings'].keys())}\n"
            f"Verifier feedback (if retrying): {feedback or '(none)'}\n\n"
            "Choose ONLY the agents needed (1, 2, or all 3) and write a focused sub-query for each.\n"
            'Return strict JSON: {"agents": ["doc_agent", "sql_agent", "web_agent"], '
            '"queries": {"doc_agent": "...", "sql_agent": "...", "web_agent": "..."}, "reason": "..."}'
        )
        reply = llm.invoke([HumanMessage(content=prompt)])
        parsed = parse_json_object(reply.content or "")
        allowed = {"doc_agent", "sql_agent", "web_agent"}
        chosen = [a for a in parsed.get("agents", []) if a in allowed]
        if not chosen:
            chosen = ["doc_agent"]
        sub_queries = {k: str(v) for k, v in (parsed.get("queries") or {}).items() if k in allowed}
        for agent_name in chosen:
            sub_queries.setdefault(agent_name, state["question"])

        reason = str(parsed.get("reason", "Routed based on question intent."))
        return {
            "plan": chosen,
            "pending_agents": chosen,
            "sub_queries": {**state.get("sub_queries", {}), **sub_queries},
            "verifier_feedback": "",
            "trace": state["trace"]
            + [
                {
                    "agent": "orchestrator",
                    "action": f"delegate={chosen} (iter {state['iteration'] + 1})",
                    "observation": reason,
                }
            ],
        }

