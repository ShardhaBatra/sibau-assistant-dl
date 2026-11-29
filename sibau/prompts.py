"""Prompts. The SAME functions build prompts for training data, inference and evaluation,
so the fine-tuned model sees at test time exactly the format it was trained on."""
import re

REFUSAL = ("I don't have enough information about this in the university documents. "
           "Please check with the relevant office to confirm.")

SYSTEM_RAG = (
    "You are the SIBAU Assistant, a helpful assistant for students of Sukkur IBA University. "
    "Answer ONLY from the provided context. If the context does not contain the answer, say that "
    "you don't have enough information and suggest contacting the relevant office. "
    "Be concise and do not invent rules, numbers or deadlines."
)
SYSTEM_NO_CTX = (
    "You are the SIBAU Assistant, a helpful assistant for students of Sukkur IBA University. "
    "Answer questions about university rules and policies. If you are not sure of the answer, say "
    "that you don't have enough information and suggest contacting the relevant office. "
    "Be concise and do not invent rules, numbers or deadlines."
)

_REFUSAL_PATTERNS = re.compile(
    r"(don'?t|do not|doesn'?t|does not)\s+have\s+(enough\s+)?information|not enough information|"
    r"cannot find|can'?t find|no information|not (mentioned|covered|specified) in",
    re.I,
)


def is_refusal(text: str) -> bool:
    """True if the answer is a 'not found' style refusal."""
    return bool(_REFUSAL_PATTERNS.search(text or ""))


def format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] {c['doc']} > {c['section']}\n{c['body']}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict] | None = None) -> list[dict]:
    """chunks=None -> no-retrieval prompt (modes A and C). A list -> RAG prompt (modes B and D)."""
    if chunks is None:
        return [{"role": "system", "content": SYSTEM_NO_CTX},
                {"role": "user", "content": question.strip()}]
    user = f"Context:\n{format_context(chunks)}\n\nQuestion: {question.strip()}"
    return [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": user}]
