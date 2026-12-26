"""LLM factory (Groq default, Gemini/Ollama switchable via .env) + usage tracker."""
import os
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

load_dotenv()


@dataclass
class RunMetrics:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    start_time: float = field(default_factory=time.perf_counter)
    latency_s: float = 0.0

    def finish(self) -> dict[str, Any]:
        self.latency_s = round(time.perf_counter() - self.start_time, 3)
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "latency_s": self.latency_s,
        }


class MetricsCallbackHandler(BaseCallbackHandler):
    """Captures LLM call count and input/output token usage across LangChain calls."""

    def __init__(self, metrics: RunMetrics):
        super().__init__()
        self.metrics = metrics

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.metrics.llm_calls += 1
        # Check llm_output (Groq / OpenAI style)
        usage = None
        if response.llm_output and isinstance(response.llm_output, dict):
            usage = response.llm_output.get("token_usage") or response.llm_output.get("usage_metadata")
        if usage and isinstance(usage, dict):
            self.metrics.input_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            self.metrics.output_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            return
        # Fallback: inspect generation message usage_metadata (newer LangChain providers)
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg else None
                if isinstance(meta, dict):
                    self.metrics.input_tokens += int(meta.get("input_tokens") or 0)
                    self.metrics.output_tokens += int(meta.get("output_tokens") or 0)
                    return


def get_llm_provider_info() -> dict[str, str]:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "gemini":
        return {"provider": "gemini", "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")}
    if provider == "ollama":
        return {"provider": "ollama", "model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b")}
    return {"provider": "groq", "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")}


def get_llm(temperature: float = 0.0):
    """Instantiate the configured chat model."""
    info = get_llm_provider_info()
    provider, model = info["provider"], info["model"]

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError("Missing GROQ_API_KEY in environment/.env.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=api_key, temperature=temperature, max_retries=2)

    if provider == "gemini":
        api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError("Missing GEMINI_API_KEY in environment/.env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=temperature)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(model=model, base_url=base_url, temperature=temperature)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}. Use groq, gemini, or ollama.")


def get_max_iterations() -> int:
    try:
        return max(1, int(os.getenv("MAX_ITERATIONS", "3")))
    except ValueError:
        return 3
