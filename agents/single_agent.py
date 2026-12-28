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
        if state["iteration"] >= state["max_iterations"]:
            convo.append(
                HumanMessage(
                    content="Iteration limit reached. Provide your final grounded answer now without calling more tools."
                )
            )
            reply = llm.invoke(convo)
            return {
                "messages": [reply],
                "draft": (reply.content or "").strip(),
                "needs_retry": False,
                "reflection_note": "",
                "trace": state["trace"]
                + [{"agent": "single_agent", "action": "final_answer_budget", "observation": (reply.content or "")[:240]}],
            }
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
        return {"messages": tool_messages, "sources": dedupe_sources(new_sources), "trace": new_trace}

    def reflect_node(state: SingleAgentState):
        # Skip LLM reflection if no iterations left or answer already admits insufficient info
        if state["iteration"] >= state["max_iterations"]:
            return {
                "needs_retry": False,
                "trace": state["trace"]
                + [{"agent": "reflection", "action": "stop", "observation": "Max iterations reached"}],
            }
        # Only run a reflection check when the model drafted an answer
        check_prompt = (
            "Evaluate whether the draft answer completely and accurately answers the user's question "
            "using the gathered sources.\n"
            f"Question: {state['question']}\n"
            f"Sources retrieved count: {len(state['sources'])}\n"
            f"Draft answer: {state['draft'][:1000]}\n"
            'Respond in strict JSON: {"sufficient": true|false, "feedback": "short reason or reformulated query hint"}'
        )
        verdict_msg = llm.invoke([HumanMessage(content=check_prompt)])
        verdict = parse_json_object(verdict_msg.content or "")
        sufficient = bool(verdict.get("sufficient", True))
        feedback = str(verdict.get("feedback", "")).strip()
        if not sufficient and state["iteration"] < state["max_iterations"]:
            return {
                "needs_retry": True,
                "reflection_note": feedback or "Reformulate query and check missing sources.",
                "iteration": state["iteration"] + 1,
                "trace": state["trace"]
                + [{"agent": "reflection", "action": "retry", "observation": feedback}],
            }
        return {
            "needs_retry": False,
            "trace": state["trace"]
            + [{"agent": "reflection", "action": "approve", "observation": feedback or "Answer grounded"}],
        }

    def route_after_guard(state: SingleAgentState):
        return END if state["blocked"] else "agent"

    def route_after_agent(state: SingleAgentState):
        last_msg = state["messages"][-1]
        has_calls = bool(getattr(last_msg, "tool_calls", None))
        if has_calls and state["iteration"] <= state["max_iterations"]:
            return "tools"
        return "reflect"

    def route_after_reflect(state: SingleAgentState):
        return "agent" if state["needs_retry"] else END

    graph = StateGraph(SingleAgentState)
    graph.add_node("guardrail_in", guardrail_in)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("reflect", reflect_node)

    graph.add_edge(START, "guardrail_in")
    graph.add_conditional_edges("guardrail_in", route_after_guard, {END: END, "agent": "agent"})
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "reflect": "reflect"})
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("reflect", route_after_reflect, {"agent": "agent", END: END})
    return graph.compile(checkpointer=_MEMORY)


def run_single_agent(
    question: str,
    thread_id: str = "single-default",
    docs_only: bool = False,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    metrics = RunMetrics()
    cb = MetricsCallbackHandler(metrics)
    budget = max_iterations or get_max_iterations()
    mode = "single_agent_docs" if docs_only else "single_agent"

    try:
        llm = get_llm(temperature=0.0)
        app = _build_graph(llm, docs_only=docs_only)
        initial: SingleAgentState = {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "draft": "",
            "sources": [],
            "trace": [],
            "iteration": 0,
            "max_iterations": budget,
            "blocked": False,
            "docs_only": docs_only,
            "needs_retry": False,
            "reflection_note": "",
        }
        final_state = app.invoke(
            initial,
            config={
                "configurable": {"thread_id": f"{mode}:{thread_id}"},
                "callbacks": [cb],
                "recursion_limit": 20,
            },
        )
        answer = final_state.get("draft") or ""
        if not answer and final_state.get("messages"):
            answer = str(final_state["messages"][-1].content).strip()
        return {
            "mode": mode,
            "question": question,
            "answer": answer,
            "sources": dedupe_sources(final_state.get("sources", [])),
            "trace": final_state.get("trace", []),
            "metrics": metrics.finish(),
            "refused": final_state.get("blocked", False),
        }
    except Exception as exc:
        return {
            "mode": mode,
            "question": question,
            "answer": f"Single-agent execution error: {exc}",
            "sources": [],
            "trace": [{"agent": "error", "action": "exception", "observation": str(exc)}],
            "metrics": metrics.finish(),
            "refused": True,
        }
