"""One entry point for the four configurations.

A = base model, no retrieval
B = base model + RAG
C = fine-tuned model, no retrieval
D = fine-tuned model + RAG
"""
import sys
import time

from . import config
from .llm import get_llm
from .prompts import REFUSAL, build_messages, is_refusal
from .rag import evidence_guard, numeric_claim_warnings
from .retriever import Retriever
from .grounding import select_generation_context, structured_answer, finalize_answer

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


def _source(chunk: dict) -> dict:
    return {
        "id": chunk["id"],
        "doc": chunk.get("doc", ""),
        "section": chunk.get("section", ""),
        "page": chunk.get("page"),
        "score": round(float(chunk.get("score", 0.0)), 4),
        "rerank_score": (
            round(float(chunk["rerank_score"]), 4)
            if chunk.get("rerank_score") is not None else None
        ),
        "snippet": (chunk.get("body") or chunk.get("text") or "")[:350],
    }


def prepare_with_status(question: str, mode: str):
    """Return messages, chunks, shortcut answer and evidence status."""
    cfg = MODES[mode]
    if not cfg["rag"]:
        return build_messages(question), [], None, "not_applicable"

    retriever = get_retriever()
    chunks = retriever.search(question, k=config.TOP_K)
    chunks = select_generation_context(question, chunks, retriever.chunks)
    if not chunks and config.GUARDRAIL_NO_CONTEXT:
        return None, [], REFUSAL, "no_retrieved_passages"

    guard_reason = evidence_guard(question, chunks)
    if guard_reason and config.GUARDRAIL_NO_CONTEXT:
        return None, [], REFUSAL, guard_reason

    exact = structured_answer(question, chunks)
    return build_messages(question, chunks), chunks, exact, "source_fields" if exact else "retrieved_context"


def prepare(question: str, mode: str):
    """Backward-compatible three-value prepare API."""
    messages, chunks, shortcut, _status = prepare_with_status(question, mode)
    return messages, chunks, shortcut


def answer(question: str, mode: str = "D") -> dict:
    mode = mode.upper()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")

    t0 = time.perf_counter()
    messages, chunks, shortcut, evidence_status = prepare_with_status(question, mode)
    text = (
        shortcut
        if shortcut is not None
        else get_llm(MODES[mode]["model"]).generate(messages)
    )
    raw_answer = text if shortcut is None else None
    grounded = (
        finalize_answer(question, chunks, text)
        if chunks and MODES[mode]["rag"] and evidence_status in ("retrieved_context", "source_fields")
        else {"answer": text, "answer_origin": "guard" if shortcut else "model", "verification_warnings": []}
    )
    text = grounded["answer"]

    numeric_check_ran = bool(chunks) and not is_refusal(text)
    numeric_warnings = numeric_claim_warnings(text, question, chunks) if numeric_check_ran else []
    warnings = list(dict.fromkeys(grounded["verification_warnings"] + numeric_warnings))
    return {
        "answer": text,
        "raw_answer": raw_answer,
        "model_called": shortcut is None,
        "answer_origin": grounded["answer_origin"],
        "mode": mode,
        "sources": [_source(chunk) for chunk in chunks],
        "refused": is_refusal(text),
        "latency_s": round(time.perf_counter() - t0, 3),
        "evidence_status": evidence_status,
        "numeric_check_passed": (not numeric_warnings) if numeric_check_ran else None,
        "verification_warnings": warnings,
    }


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the minimum attendance required?"
    mode = sys.argv[2] if len(sys.argv) > 2 else "D"
    result = answer(question, mode)
    print(result["answer"])
    for source in result["sources"]:
        print(f"  - {source['doc']} > {source['section']} (score {source['score']})")
