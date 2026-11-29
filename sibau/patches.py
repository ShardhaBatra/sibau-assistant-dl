"""Demo-quality improvements for the SIBAU Assistant. Import once, before using the pipeline:

    import sibau.patches        # (Colab: also set SIBAU_LLM_BACKEND=hf first)

What it changes (nothing else in the project is touched):
  1. Retrieval: dense (e5) + keyword (TF-IDF) candidates, reranked by a multilingual cross-encoder.
     The refusal guardrail still uses the dense similarity threshold (config.MIN_SCORE).
  2. Roman Urdu words are expanded with English keywords before retrieval.
  3. Number guard: if the answer contains numbers that are not in the retrieved context,
     a warning is appended and result["verified"] is False.
  4. Roman Urdu questions: the 1.5B model cannot write clean Roman Urdu, so the answer is the best
     matching passage from the documents (English) with its source, instead of generated text.
"""
import os
import re

import numpy as np

from . import config, pipeline, retriever

RERANK_MODEL = os.getenv("SIBAU_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
USE_RERANK = os.getenv("SIBAU_RERANK", "1") == "1"
CANDIDATES = 20

EXP = {"hazri": "attendance", "attendance": "attendance absences", "absent": "absences",
       "imtihan": "examination", "exam": "examination", "paise": "fee", "fees": "fee tuition",
       "fee": "fee tuition", "wapas": "refund", "chhutti": "leave", "cheating": "unfair means",
       "withdraw": "withdrawal course", "fail": "F grade failure", "kitabein": "books library"}

RU_WORDS = set("kitni kitne kya kaise kab kahan hai hain ke ki ka mein par se ko nahi karna chahiye "
               "milti milta hota hoti liye wapas".split())

_NUM_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


def expand_query(q: str) -> str:
    add = [EXP[w] for w in re.findall(r"[a-z]+", q.lower()) if w in EXP]
    return q + (" " + " ".join(add) if add else "")


def is_roman_urdu(q: str) -> bool:
    return sum(w in RU_WORDS for w in re.findall(r"[a-z]+", q.lower())) >= 2


def numbers_in(text: str) -> set:
    t = text.lower().replace(",", "")
    t = re.sub(r"[a-z]+", lambda m: _NUM_WORDS.get(m.group(0), m.group(0)), t)
    return set(re.findall(r"\d+(?:\.\d+)?", t))


_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        import torch
        _reranker = CrossEncoder(RERANK_MODEL, max_length=512,
                                 device="cuda" if torch.cuda.is_available() else "cpu")
    return _reranker


def _search(self, query, k=None, min_score=None):
    k = k or config.TOP_K
    min_score = config.MIN_SCORE if min_score is None else min_score
    qx = expand_query(query)
    dense = self.matrix @ self.embedder.encode([qx], "query")[0]
    if dense.max() < min_score:
        return []
    if getattr(self, "_tv", None) is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [c["text"] for c in self.chunks]
        self._tv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(texts)
        self._M = self._tv.transform(texts)
    sparse = (self._M @ self._tv.transform([qx]).T).toarray().ravel()
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    cand = np.argsort(-(z(dense) + 0.5 * z(sparse)))[:CANDIDATES]
    if USE_RERANK:
        rs = _get_reranker().predict([(qx, self.chunks[i]["text"]) for i in cand])
        top = [cand[j] for j in np.argsort(-rs)[:k]]
    else:
        top = list(cand[:k])
    return [{**self.chunks[i], "score": float(dense[i])} for i in top]


retriever.Retriever.search = _search

_orig_answer = pipeline.answer


def answer(question: str, mode: str = "D") -> dict:
    if is_roman_urdu(question) and pipeline.MODES[mode.upper()]["rag"]:
        chunks = pipeline.get_retriever().search(question)
        if not chunks:
            return _orig_answer(question, mode)
        best = chunks[0]
        body = " ".join(best["body"].split())[:600]
        text = ("Roman Urdu mein sahi jawab likhna mushkil hai, is liye documents ka mutaalliqa hissa "
                f"(English mein) yeh hai - {best['doc']} > {best['section']}:\n\n{body}")
        return {"answer": text, "mode": mode.upper(), "sources": [pipeline._source(c) for c in chunks],
                "refused": False, "latency_s": 0.0, "verified": True}
    r = _orig_answer(question, mode)
    r["verified"] = True
    if r["sources"] and not r["refused"]:
        by_id = pipeline.get_retriever().by_id
        ctx = " ".join(by_id[s["id"]]["text"] for s in r["sources"])
        bad = numbers_in(r["answer"]) - numbers_in(ctx) - numbers_in(question)
        if bad:
            r["verified"] = False
            r["answer"] += ("\n\n[Warning] These figures were not found in the cited documents: "
                            + ", ".join(sorted(bad)) + ". Please check the sources or the relevant office.")
    return r


pipeline.answer = answer


# 5. Fix for newer transformers: apply_chat_template(..., return_tensors="pt") returns a dict, not a tensor.
def _hf_generate(self, messages, max_new_tokens=None, temperature=None) -> str:
    import torch
    text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    enc = self.tok(text, return_tensors="pt").to(self.model.device)
    temp = 0.0 if temperature is None else temperature
    with torch.no_grad():
        out = self.model.generate(
            **enc, max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
            do_sample=temp > 0, temperature=temp if temp > 0 else None,
            pad_token_id=self.tok.eos_token_id)
    return self.tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


from . import llm as _llm  # noqa: E402

_llm.HFLLM.generate = _hf_generate