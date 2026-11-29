"""One entry point for the four configurations.

  A = base model, no retrieval        B = base model + RAG
  C = fine-tuned, no retrieval        D = fine-tuned + RAG   (the full system)
"""
import sys
import time

from . import config
from .llm import get_llm
from .prompts import REFUSAL, build_messages, is_refusal
from .retriever import Retriever

MODES = {
    "A": {"label": "Base model only", "model": "base", "rag": False},
    "B": {"label": "Base model + RAG", "model": "base", "rag": True},
    "C": {"label": "Fine-tuned only", "model": "ft", "rag": False},
    "D": {"label": "Fine-tuned + RAG", "model": "ft", "rag": True},
}

_retriever = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever.load(config.INDEX_DIR)
    return _retriever


def set_retriever(r: Retriever):
    global _retriever
    _retriever = r


def _source(c):
    return {"id": c["id"], "doc": c["doc"], "section": c["section"], "page": c["page"],
            "score": round(c["score"], 3), "snippet": c["body"][:300]}


def prepare(question: str, mode: str):
    """Returns (messages or None, chunks, short_circuit_answer or None)."""
    cfg = MODES[mode]
    if not cfg["rag"]:
        return build_messages(question), [], None
    chunks = get_retriever().search(question)
    if not chunks and config.GUARDRAIL_NO_CONTEXT:
        return None, [], REFUSAL
    return build_messages(question, chunks), chunks, None


def answer(question: str, mode: str = "D") -> dict:
    mode = mode.upper()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    t0 = time.time()
    messages, chunks, shortcut = prepare(question, mode)
    text = shortcut if shortcut is not None else get_llm(MODES[mode]["model"]).generate(messages)
    return {"answer": text, "mode": mode, "sources": [_source(c) for c in chunks],
            "refused": is_refusal(text), "latency_s": round(time.time() - t0, 3)}


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is the minimum attendance required?"
    m = sys.argv[2] if len(sys.argv) > 2 else "D"
    r = answer(q, m)
    print(r["answer"])
    for s in r["sources"]:
        print(f"  - {s['doc']} > {s['section']} (score {s['score']})")
