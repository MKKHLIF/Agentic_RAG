"""Streamlit UI for the Multi-Source Agentic RAG HTTP Status Assistant."""
import uuid
import streamlit as st

from agents.multi_agent import run_multi_agent
from agents.single_agent import run_single_agent
from classic_rag import run_classic_rag
from llm import get_llm_provider_info

st.set_page_config(page_title="Agentic RAG — HTTP Status Codes", page_icon="🔎", layout="wide")

st.title("🔎 Agentic RAG — HTTP Status Codes Assistant")
st.caption("Local RFC corpus (6585, 7538, 7725) · Read-only SQLite incident logs · Live Web search")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]
if "chat" not in st.session_state:
    st.session_state.chat = []

with st.sidebar:
    st.header("Configuration")
    mode = st.radio(
        "Architecture",
        [
            "Multi-Agent (Orchestrator + Verifier)",
            "Single Agent (3 tools)",
            "Classic RAG (Docs only)",
        ],
        index=0,
    )
    info = get_llm_provider_info()
    st.info(f"LLM: **{info['provider']}** / `{info['model']}`")
    st.caption(f"Conversation thread: `{st.session_state.thread_id}`")

    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.chat = []
        st.rerun()

    st.divider()
    st.subheader("Quick test prompts")
    examples = [
        "What does HTTP 429 mean according to the RFC?",
        "Which service had the highest total HTTP 429 requests in our database?",
        "What does HTTP 451 mean, and how many 451 requests did eu-content-proxy log?",
        "What is the latest RFC status of HTTP 308 permanent redirect?",
        "Compare HTTP 429 in RFC 6585, our public-api incident logs, and Cloudflare's current rate-limiting docs.",
        "How tall is the Eiffel Tower?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_prompt = ex

for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant" and turn.get("meta"):
            meta = turn["meta"]
            m = meta.get("metrics", {})
            st.caption(
                f"Mode: `{meta['mode']}` · Latency: **{m.get('latency_s', 0)}s** · "
                f"LLM calls: **{m.get('llm_calls', 0)}** · "
                f"Tokens: **{m.get('total_tokens', 0)}** "
                f"(in: {m.get('input_tokens', 0)}, out: {m.get('output_tokens', 0)})"
            )
            with st.expander("Sources & execution trace"):
                sources = meta.get("sources", [])
                if sources:
                    st.markdown("**Sources used:**")
                    for s in sources:
                        if s["type"] == "doc":
                            st.markdown(f"- 📄 **{s['title']}** (score: `{s.get('score')}`)")
                        elif s["type"] == "sql":
                            st.markdown(f"- 🗄️ **{s['title']}** — {s.get('row_count', 0)} row(s): `{s.get('query', '')}`")
                        elif s["type"] == "web":
                            st.markdown(f"- 🌐 [{s['title']}]({s.get('url', '')})")
                else:
                    st.markdown("_No external sources cited._")

                trace = meta.get("trace", [])
                if trace:
                    st.markdown("**Trace:**")
                    st.json(trace)

user_prompt = st.chat_input("Ask about HTTP status codes, service incident logs, or recent web standards...")
if "pending_prompt" in st.session_state:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    st.session_state.chat.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and querying sources..."):
            if mode.startswith("Multi-Agent"):
                result = run_multi_agent(user_prompt, thread_id=st.session_state.thread_id)
            elif mode.startswith("Single Agent"):
                result = run_single_agent(user_prompt, thread_id=st.session_state.thread_id)
            else:
                result = run_classic_rag(user_prompt)

        st.markdown(result["answer"])
        m = result.get("metrics", {})
        st.caption(
            f"Mode: `{result['mode']}` · Latency: **{m.get('latency_s', 0)}s** · "
            f"LLM calls: **{m.get('llm_calls', 0)}** · "
            f"Tokens: **{m.get('total_tokens', 0)}** "
            f"(in: {m.get('input_tokens', 0)}, out: {m.get('output_tokens', 0)})"
        )
        with st.expander("Sources & execution trace"):
            if result.get("sources"):
                st.markdown("**Sources used:**")
                for s in result["sources"]:
                    if s["type"] == "doc":
                        st.markdown(f"- 📄 **{s['title']}** (score: `{s.get('score')}`)")
                    elif s["type"] == "sql":
                        st.markdown(f"- 🗄️ **{s['title']}** — {s.get('row_count', 0)} row(s): `{s.get('query', '')}`")
                    elif s["type"] == "web":
                        st.markdown(f"- 🌐 [{s['title']}]({s.get('url', '')})")
            else:
                st.markdown("_No external sources cited._")
            if result.get("trace"):
                st.markdown("**Trace:**")
                st.json(result["trace"])

    st.session_state.chat.append({"role": "assistant", "content": result["answer"], "meta": result})
