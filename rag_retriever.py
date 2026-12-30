"""Reused local RFC retriever from the previous mini-rag project.

Loads rfc6585.pdf, rfc7538.pdf, and rfc7725.pdf, chunks by section/page
(64 words, 12-word overlap), embeds with quantized multilingual MiniLM (ONNX),
and ranks passages with cosine similarity plus HTTP status-code boosts.
"""
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pypdf import PdfReader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
SIZE, OVERLAP, DEFAULT_K = 64, 12, 3
SCORE_THRESHOLD = 0.34
REFUSAL_MSG = "The local RFC corpus does not contain enough information to answer this."


def resolve_models_dir() -> Path:
    candidates = [
        Path(os.getenv("RAG_MODELS_DIR", "")) if os.getenv("RAG_MODELS_DIR") else None,
        ROOT / "models",
        ROOT.parent / "RAG" / "mini-rag" / "models",
    ]
    for path in candidates:
        if path and (path / "model_quantized.onnx").exists() and (path / "tokenizer.json").exists():
            return path
    raise FileNotFoundError(
        "MiniLM ONNX files (model_quantized.onnx, tokenizer.json) were not found. "
        "Copy them into ./models or set RAG_MODELS_DIR in your .env file."
    )


def load_pdfs(corpus_dir: Path | None = None) -> dict[str, PdfReader]:
    folder = corpus_dir or (ROOT / "corpus")
    return {p.name: PdfReader(p) for p in sorted(folder.glob("*.pdf"))}


def extract_page_text(page) -> str:
    text = page.extract_text() or ""
    text = re.sub(r"(?m)^RFC \d{4} +.*$|^.*\[Page \d+\]\s*$", "", text)
    text = re.sub(r"(?m)^.*(?:\. *){4,}.*$", "", text)
    text = re.sub(r"<html>.*?</html>", "", text, flags=re.S | re.I)
    text = re.sub(r"(?m)^(\d+\.)+\s{2,}", "\n", text)
    return "\n".join(" ".join(s.split()) for s in text.split("\n\n") if s.strip())


def chunk_docs(docs: dict[str, PdfReader]) -> list[dict]:
    chunks = []
    for name, pdf in docs.items():
        for page_num, page in enumerate(pdf.pages, 1):
            for section in extract_page_text(page).splitlines():
                words = section.split()
                for i in range(0, len(words), SIZE - OVERLAP):
                    chunks.append(
                        {
                            "id": len(chunks) + 1,
                            "source": name,
                            "page": page_num,
                            "texte": " ".join(words[i : i + SIZE]),
                        }
                    )
                    if i + SIZE >= len(words):
                        break
    return chunks


def _onnx_session(model_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


class MiniLMEncoder:
    def __init__(self, models_dir: Path):
        tok = Tokenizer.from_file(str(models_dir / "tokenizer.json"))
        if hasattr(tok, "enable_padding"):
            tok.enable_padding(pad_id=1, pad_token="<pad>")
            tok.enable_truncation(max_length=256)
            self.tok = tok
        else:
            from tokenizers import Padding, Truncation

            tok.padding = Padding(pad_id=1, pad_token="<pad>")
            tok.truncation = Truncation(max_length=256)
            self.tok = tok.compile()
        self.model = _onnx_session(models_dir / "model_quantized.onnx")

    def encode(self, texts: list[str]) -> np.ndarray:
        batches = []
        for i in range(0, len(texts), 16):
            tokens = self.tok.encode_batch(texts[i : i + 16])
            ids = np.array([t.ids for t in tokens], dtype=np.int64)
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            out = self.model.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            pooled = (out * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
            norm = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
            batches.append(pooled / norm)
        return np.vstack(batches).astype("float32")


class RFCIndex:
    """Thin wrapper matching the original mini-rag Index interface."""

    def __init__(self, corpus_dir: Path | None = None, index_path: Path | None = None):
        self.docs = load_pdfs(corpus_dir)
        self.chunks = chunk_docs(self.docs)
        self.models_dir = resolve_models_dir()
        self.encoder = MiniLMEncoder(self.models_dir)
        self.index_path = index_path or (ROOT / "index.npz")
        self.vectors = self._load_or_build()

    def _load_or_build(self) -> np.ndarray:
        texts = [c["texte"] for c in self.chunks]
        if self.index_path.exists():
            with np.load(self.index_path, allow_pickle=False) as f:
                if f["textes"].tolist() == texts:
                    return f["vecteurs"]
        vectors = self.encoder.encode(texts)
        np.savez(self.index_path, textes=texts, vecteurs=vectors)
        return vectors

    def search(self, question: str, k: int = DEFAULT_K) -> list[dict]:
        scores = self.vectors @ self.encoder.encode([question])[0]
        codes = list(dict.fromkeys(re.findall(r"\b[1-5]\d\d\b", question)))
        ranked = scores.copy()
        for i, chunk in enumerate(self.chunks):
            if any(re.search(rf"\b{code}\b", chunk["texte"]) for code in codes):
                ranked[i] += 0.2
            title = re.match(r"^(\d{3}) .{1,55}?status code indicates", chunk["texte"], re.I)
            if title and (not codes or title[1] in codes):
                ranked[i] += 0.2 if codes else 0.05
        order = np.argsort(-ranked, kind="stable").tolist()
        picked = []
        # Reserve one slot per explicitly mentioned HTTP code (helpful for comparisons)
        for code in codes:
            matches = [i for i in order if re.search(rf"\b{code}\b", self.chunks[i]["texte"])]
            if matches:
                picked.append(matches[0])
        top = list(dict.fromkeys(picked + order))[:k]
        return [dict(self.chunks[i], score=round(float(scores[i]), 3)) for i in top]


_INDEX_SINGLETON: RFCIndex | None = None


def get_rfc_index() -> RFCIndex:
    global _INDEX_SINGLETON
    if _INDEX_SINGLETON is None:
        _INDEX_SINGLETON = RFCIndex()
    return _INDEX_SINGLETON
