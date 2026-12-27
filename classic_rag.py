"""Baseline Classic RAG pipeline (documents only, single LLM call, no agent loop).

Used as the "before" reference in the comparative performance study against
the Single-Agent and Multi-Agent architectures, using the exact same LLM.
"""
from langchain_core.messages import HumanMessage, SystemMessage

from guardrails import check_user_input
from llm import MetricsCallbackHandler, RunMetrics, get_llm
from rag_retriever import DEFAULT_K, REFUSAL_MSG, SCORE_THRESHOLD
from tools.doc_tool import search_rfc_docs

CLASSIC_SYSTEM = (
    "You are a concise technical assistant answering questions about HTTP status codes "
    "using ONLY the provided RFC excerpts. "
    "If the excerpts do not contain enough information to answer reliably, say exactly: "
    f"'{REFUSAL_MSG}' "
    "Always cite the RFC filename and page number for facts you use."
)


def run_classic_rag(question: str, k: int = DEFAULT_K) -> dict:
    metrics = RunMetrics()
    guard = check_user_input(question)
    if not guard.allowed:
        return {
            "mode": "classic_rag",
            "question": question,
            "answer": guard.reason,
            "sources": [],
            "trace": [{"step": "guardrail_in", "status": guard.category, "observation": guard.reason}],
            "metrics": metrics.finish(),
            "refused": True,
        }

    doc_res = search_rfc_docs(question, k=k)
    passages = doc_res.get("passages", [])
    trace = [
        {
            "step": "doc_search",
            "action": f"search_rfc_docs(k={k})",
            "observation": f"best_score={doc_res.get('best_score', 0.0)}, passages={len(passages)}",
        }
    ]

    if not passages or not doc_res.get("above_threshold", False):
        return {
            "mode": "classic_rag",
            "question": question,
            "answer": REFUSAL_MSG,
            "sources": [],
            "trace": trace,
            "metrics": metrics.finish(),
            "refused": True,
        }

    context_blocks = [
        f"[{p['source']}, p.{p['page']}, score={p['score']}]\n{p['texte']}"
        for p in passages
    ]
    user_prompt = "Context:\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {question}"

    try:
        llm = get_llm(temperature=0.0)
        cb = MetricsCallbackHandler(metrics)
        reply = llm.invoke(
            [SystemMessage(content=CLASSIC_SYSTEM), HumanMessage(content=user_prompt)],
            config={"callbacks": [cb]},
        )
        answer = (reply.content or "").strip()
    except Exception as exc:
        answer = f"Error generating answer: {exc}"
        trace.append({"step": "llm_error", "observation": str(exc)})
        return {
            "mode": "classic_rag",
            "question": question,
            "answer": answer,
            "sources": [],
            "trace": trace,
            "metrics": metrics.finish(),
            "refused": True,
        }

    refused = REFUSAL_MSG.lower() in answer.lower()
    sources = (
        []
        if refused
        else [
            {
                "type": "doc",
                "title": f"{p['source']} (p. {p['page']})",
                "score": p["score"],
                "snippet": p["texte"][:220],
            }
            for p in passages
        ]
    )
    trace.append({"step": "generate", "observation": f"answer_len={len(answer)}, refused={refused}"})
    return {
        "mode": "classic_rag",
        "question": question,
        "answer": answer,
        "sources": sources,
        "trace": trace,
        "metrics": metrics.finish(),
        "refused": refused,
    }
