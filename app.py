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
