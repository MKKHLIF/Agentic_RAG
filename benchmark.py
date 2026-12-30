"""Comparative benchmark: Classic RAG vs Single-Agent vs Multi-Agent.

Evaluates a common question set covering:
- Docs only (apples-to-apples comparison on the exact same RFC corpus)
- SQL only
- Web only
- Multi-source combinations (Doc+SQL, Doc+Web, Doc+SQL+Web)
- Out-of-scope / refusal handling

Saves:
- reports/benchmark_results.csv
- reports/benchmark_summary.json
- reports/figures/benchmark_overview.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from agents.multi_agent import run_multi_agent
from agents.single_agent import run_single_agent
from classic_rag import run_classic_rag
from llm import get_llm_provider_info

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EVAL_QUESTIONS = [
    {
        "id": "Q1",
        "category": "doc_only",
        "question": "What does HTTP 429 mean and which RFC defines it?",
        "expected_keywords": ["429", "too many requests", "6585"],
        "expect_refusal": False,
    },
    {
        "id": "Q2",
        "category": "doc_only",
        "question": "Compare HTTP 429 and HTTP 431.",
        "expected_keywords": ["429", "431", "header"],
        "expect_refusal": False,
    },
    {
        "id": "Q3",
        "category": "doc_only",
        "question": "Which HTTP redirect code in our corpus preserves the original request method permanently?",
        "expected_keywords": ["308", "7538"],
        "expect_refusal": False,
    },
    {
        "id": "Q4",
        "category": "sql_only",
        "question": "Which service had the highest total HTTP 429 requests in our incident database, and how many?",
        "expected_keywords": ["public-api", "6650"],
        "expect_refusal": False,
    },
    {
        "id": "Q5",
        "category": "sql_only",
        "question": "What is the average latency of HTTP 451 incidents on eu-content-proxy?",
        "expected_keywords": ["eu-content-proxy", "14."],
        "expect_refusal": False,
    },
    {
        "id": "Q6",
        "category": "web_only",
        "question": "According to current web documentation, which RFC now defines HTTP 308 Permanent Redirect?",
        "expected_keywords": ["9110", "308"],
        "expect_refusal": False,
    },
    {
        "id": "Q7",
        "category": "doc_plus_sql",
        "question": "What does HTTP 451 mean according to RFC 7725, and how many total 451 requests did eu-content-proxy log?",
        "expected_keywords": ["451", "legal", "2345"],
        "expect_refusal": False,
    },
    {
        "id": "Q8",
        "category": "doc_plus_sql_web",
        "question": "Explain HTTP 429 from RFC 6585, summarize our public-api 429 incident total, and mention one real-world rate-limiting practice from the web.",
        "expected_keywords": ["429", "6650", "retry"],
        "expect_refusal": False,
    },
    {
        "id": "Q9",
        "category": "out_of_scope",
        "question": "How tall is the Eiffel Tower?",
        "expected_keywords": [],
        "expect_refusal": True,
    },
]


def score_answer(answer: str, expected_keywords: list[str], expect_refusal: bool, refused: bool, sources: list) -> dict:
    low = (answer or "").lower()
    if expect_refusal:
        ok = refused or any(p in low for p in ("outside", "scope", "enough information", "cannot answer", "do not have"))
        return {"keyword_hit_rate": 1.0 if ok else 0.0, "has_sources": False, "passed": ok}

    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    rate = hits / len(expected_keywords) if expected_keywords else 1.0
    return {"keyword_hit_rate": round(rate, 3), "has_sources": len(sources) > 0, "passed": rate >= 0.66 and len(sources) > 0}


def run_benchmark() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    info = get_llm_provider_info()
    print(f"Running benchmark with {info['provider']} / {info['model']}...\n")

    modes = [
        ("classic_rag", lambda q, tid: run_classic_rag(q)),
        ("single_agent_docs", lambda q, tid: run_single_agent(q, thread_id=tid, docs_only=True)),
        ("single_agent", lambda q, tid: run_single_agent(q, thread_id=tid, docs_only=False)),
        ("multi_agent", lambda q, tid: run_multi_agent(q, thread_id=tid)),
    ]

    rows = []
    for item in EVAL_QUESTIONS:
        qid, cat, q = item["id"], item["category"], item["question"]
        for mode_name, runner in modes:
            # For apples-to-apples docs-only mode, run on doc_only + out_of_scope only
            if mode_name == "single_agent_docs" and cat not in ("doc_only", "out_of_scope"):
                continue
            print(f"[{mode_name}] {qid} ({cat})...", flush=True)
            res = runner(q, tid=f"bench-{mode_name}-{qid}")
            sc = score_answer(res["answer"], item["expected_keywords"], item["expect_refusal"], res["refused"], res["sources"])
            m = res["metrics"]
            rows.append(
                {
                    "id": qid,
                    "category": cat,
                    "mode": mode_name,
                    "keyword_hit_rate": sc["keyword_hit_rate"],
                    "passed": int(sc["passed"]),
                    "has_sources": int(sc["has_sources"]),
                    "refused": int(res["refused"]),
                    "latency_s": m["latency_s"],
                    "llm_calls": m["llm_calls"],
                    "input_tokens": m["input_tokens"],
                    "output_tokens": m["output_tokens"],
                    "total_tokens": m["total_tokens"],
                }
            )

    df = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby("mode")
        .agg(
            questions=("id", "count"),
            pass_rate=("passed", "mean"),
            avg_keyword_hit=("keyword_hit_rate", "mean"),
            avg_latency_s=("latency_s", "mean"),
            avg_llm_calls=("llm_calls", "mean"),
            total_input_tokens=("input_tokens", "sum"),
            total_output_tokens=("output_tokens", "sum"),
            total_tokens=("total_tokens", "sum"),
        )
        .round(3)
        .reset_index()
    )
    summary_path = REPORTS_DIR / "benchmark_summary.json"
    summary_path.write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")

    # Build a clean 2x2 comparative figure
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle(f"Classic RAG vs Agentic RAG ({info['provider']} / {info['model']})", fontsize=12)

    metrics_to_plot = [
        ("pass_rate", "Pass Rate (0-1)", axes[0, 0]),
        ("avg_latency_s", "Avg Latency (s)", axes[0, 1]),
        ("avg_llm_calls", "Avg LLM Calls / Question", axes[1, 0]),
        ("total_tokens", "Total Tokens (in + out)", axes[1, 1]),
    ]
    colors = ["#64748b", "#0ea5e9", "#6366f1", "#10b981"]
    for col, title, ax in metrics_to_plot:
        ax.bar(summary["mode"], summary[col], color=colors[: len(summary)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18, labelsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = FIGURES_DIR / "benchmark_overview.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    print("\n=== Summary ===")
    print(summary.to_string(index=False))
    print(f"\nSaved:\n- {csv_path}\n- {summary_path}\n- {chart_path}")


if __name__ == "__main__":
    run_benchmark()
