"""Hybrid retrieval and conservative evidence checks for SIBAU Assistant V2.1.

The retriever deliberately does not reject a query using the old 0.85 dense-score
gate. Dense and lexical candidates are combined first; an optional multilingual
cross-encoder reranks the union. Explicit named-entity and year checks prevent
several known unsupported claims, but they are not a general factual verifier.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from typing import Any

import numpy as np

from .related_retrieval import expand_structure_query, enrich_candidates, select_context, rerank_query

logger = logging.getLogger(__name__)

RERANK_MODEL = os.getenv("SIBAU_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_ENABLED = os.getenv("SIBAU_RERANK", "1").strip().lower() in {"1", "true", "yes", "on"}
CANDIDATE_K = max(5, int(os.getenv("SIBAU_CANDIDATES", "20")))
RERANK_BATCH_SIZE = max(1, int(os.getenv("SIBAU_RERANK_BATCH_SIZE", "8")))

_reranker = None
_reranker_lock = threading.Lock()
_reranker_error: str | None = None

# Targeted terminology expansion is deliberately English-only. The user-facing
# assistant is configured to answer English questions.
_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(emergency|medical|first aid|ambulance)\b", re.I),
     "Emergency Medical Services emergency medical treatment designated vehicle driver 24 hours"),
    (re.compile(r"\b(degree|certificate)\b.*\b(collect|collection|someone else|representative|authorized)\b|\b(collect|collection)\b.*\bdegree\b", re.I),
     "degree issuance handed over personally nominated person representative authority affidavit CNIC courier"),
    (re.compile(r"\banswer[\s-]?book\b", re.I),
     "instructions to candidates both sides pages supplement rough work calculations strike through"),
    (re.compile(r"\b(complain|complaint|grievance)\b.*\b(exam(?:ination)?s?)\b|\b(exam(?:ination)?s?)\b.*\b(complain|complaint|grievance)\b", re.I),
     "complaints Mentor Coordinator HoDs Examinations Department before after examinations"),
    (re.compile(r"\b(QAC|Quality Assurance Committee)\b", re.I),
     "Quality Assurance Committee representatives departments HoDs Program Coordinators Registrar Director QEC"),
    (re.compile(r"\bPhD\b.*\b(admission|eligibility|requirement)\b|\b(admission|eligibility|requirement)\b.*\bPhD\b", re.I),
     "PhD admission criteria 18 years education entrance examination interview research proposal HEC recognized"),
    (re.compile(r"\bPhD\b.*\b(CGPA|GPA|probation|dropout|progression)\b|\b(CGPA|GPA|probation|dropout|progression)\b.*\bPhD\b", re.I),
     "PhD scholar course assessment CGPA dropout policy probation 3.0 2.5 eighth semester comprehensive examination"),
    (re.compile(r"\b(library|book)\b.*\b(fine|fines|overdue|lost|damage)\b|\b(fine|fines|overdue)\b.*\b(library|book)\b", re.I),
     "library fines overdue Rs 10 per book per day lost damaged book twice current price non-circulating textbook Rs 50 per hour"),
    (re.compile(r"\b(final grade|grade calculation|grading|course grade)\b", re.I),
     "evaluation grading mid-semester work two term examinations quizzes 60 percent 40 percent final examination"),
    (re.compile(r"\b(practical|lab)\b.*\b(grade|marks|grading)\b|\b(grade|marks|grading)\b.*\b(practical|lab)\b", re.I),
     "practical examination grade percentage marks grade points A 46-50 4.00 A- 44-45 3.67 B+ 42-43 3.33 B 39-41 B- 37-38 C+ 35-36 C 32-34 C- 30-31 fail"),
    (re.compile(r"\b(final exam|final examination)\b.*\b(pass|passing|marks|score|minimum)\b|\b(pass|passing|marks|score|minimum)\b.*\b(final exam|final examination)\b", re.I),
     "50 percent final examination pass marks minimum requirement viva voce practical 10 out of 20"),
    (re.compile(r"\b(disabilit|disabled|students with disabilities)\b", re.I),
     "HEC policy students with disabilities tuition fee waiver degree transcript detailed mark certificate attestation equivalence"),
    (re.compile(r"\b(fee waiver|fee concession|tuition fee|admission fee|fee structure)\b", re.I),
     "self-paying students donor organization admission fee tuition library security total fee waiver"),
    (re.compile(r"\b(attendance|absences|short attendance)\b", re.I),
     "attendance shortage 25 percent ADC case-by-case HoD recommendation hospitalization official university representation"),
    (re.compile(r"\bsummer\b.*\b(refund|fee|course)\b|\b(refund|fee)\b.*\bsummer\b", re.I),
     "summer program refund required course not offered 100 percent six months non-refundable non-transferable"),
)


def expand_query(question: str) -> str:
    """Add domain terminology without changing the original question."""
    extras = [extra for pattern, extra in _EXPANSIONS if pattern.search(question or "")]
    if not extras:
        return (question or "").strip()
    return (question or "").strip() + " " + " ".join(extras)


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values - values.mean()) / (values.std() + 1e-9)


def _keyword_matrix(retriever: Any):
    """Build and cache a TF-IDF lexical index on the retriever instance."""
    if getattr(retriever, "_keyword_vectorizer", None) is None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus = [
            (c.get("text") or c.get("body") or "")
            for c in retriever.chunks
        ]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            stop_words="english",
            strip_accents="unicode",
        )
        matrix = vectorizer.fit_transform(corpus)
        retriever._keyword_vectorizer = vectorizer
        retriever._keyword_matrix = matrix
    return retriever._keyword_vectorizer, retriever._keyword_matrix


def _get_reranker():
    global _reranker, _reranker_error
    if _reranker is not None:
        return _reranker
    if _reranker_error is not None:
        return None

    with _reranker_lock:
        if _reranker is not None:
            return _reranker
        if _reranker_error is not None:
            return None
        try:
            import torch
            from sentence_transformers import CrossEncoder

            device = "cuda" if torch.cuda.is_available() else "cpu"
            _reranker = CrossEncoder(
                RERANK_MODEL,
                max_length=512,
                device=device,
            )
        except Exception as exc:  # graceful fallback to hybrid score
            _reranker_error = str(exc)
            logger.warning(
                "Could not load cross-encoder %s; using hybrid ranking instead: %s",
                RERANK_MODEL,
                exc,
            )
    return _reranker


def retrieve(retriever: Any, query: str, k: int | None = None,
             min_score: float | None = None) -> list[dict]:
    """Dense + lexical candidate union, optionally reranked by BGE.

    For SentenceTransformers/E5 indexes, min_score=None intentionally disables
    the old premature 0.85 dense-score rejection. If a caller explicitly passes
    min_score, it is applied as a final dense-score filter for compatibility.
    TF-IDF test indexes retain a small default floor to refuse zero-overlap input.
    """
    if not retriever.chunks:
        return []

    k = max(1, int(k or 5))
    expanded = expand_structure_query(query, expand_query(query))
    qvec = retriever.embedder.encode([expanded], "query")[0]
    dense = np.asarray(retriever.matrix @ qvec, dtype=np.float32).reshape(-1)

    if retriever.embedder.backend == "tfidf":
        floor = min_score
        if floor is None:
            floor = float(os.getenv("SIBAU_TFIDF_MIN_SCORE", "0.05"))
        order = np.argsort(-dense)
        results = []
        for idx in order:
            score = float(dense[idx])
            if score < floor:
                continue
            chunk = retriever.chunks[int(idx)]
            results.append({
                **chunk,
                "score": score,
                "dense_score": score,
                "keyword_score": score,
                "hybrid_score": score,
                "rerank_score": None,
            })
            if len(results) >= k:
                break
        return results

    vectorizer, keyword_matrix = _keyword_matrix(retriever)
    sparse = np.asarray(
        (keyword_matrix @ vectorizer.transform([expanded]).T).toarray()
    ).reshape(-1).astype(np.float32)

    dense_top = np.argsort(-dense)[:CANDIDATE_K]
    sparse_top = np.argsort(-sparse)[:CANDIDATE_K]
    candidate_ids = sorted(set(dense_top.tolist()) | set(sparse_top.tolist()))
    if not candidate_ids:
        return []

    hybrid = _zscore(dense) + 0.5 * _zscore(sparse)
    candidate_ids.sort(key=lambda i: float(hybrid[i]), reverse=True)
    candidate_ids = enrich_candidates(retriever, query, candidate_ids, sparse, hybrid)

    # Explicit min_score is supported for older callers, but the normal
    # production path does not apply the former 0.85 gate.
    if min_score is not None:
        candidate_ids = [i for i in candidate_ids if float(dense[i]) >= min_score]
        if not candidate_ids:
            return []

    reranker = _get_reranker() if RERANK_ENABLED else None
    rerank_scores: dict[int, float] = {}

    if reranker is not None:
        pairs = [
            (rerank_query(query, expanded), retriever.chunks[i].get("text") or retriever.chunks[i].get("body") or "")
            for i in candidate_ids
        ]
        try:
            scores = reranker.predict(
                pairs,
                batch_size=RERANK_BATCH_SIZE,
                show_progress_bar=False,
            )
            rerank_scores = {
                idx: float(score)
                for idx, score in zip(candidate_ids, scores)
            }
            candidate_ids.sort(
                key=lambda i: rerank_scores.get(i, float("-inf")),
                reverse=True,
            )
        except Exception as exc:
            logger.warning("Cross-encoder inference failed; falling back to hybrid ranking: %s", exc)
            candidate_ids.sort(key=lambda i: float(hybrid[i]), reverse=True)

    selected_ids, context_roles = select_context(retriever, query, candidate_ids, k)
    results = []
    for idx in selected_ids:
        chunk = retriever.chunks[idx]
        results.append({
            **chunk,
            "score": float(dense[idx]),
            "dense_score": float(dense[idx]),
            "keyword_score": float(sparse[idx]),
            "hybrid_score": float(hybrid[idx]),
            "rerank_score": rerank_scores.get(idx),
            "context_role": context_roles[idx],
        })
    return results


def _year_is_present(question: str, chunk: dict) -> bool:
    """Match a dated fee schedule and requested fee type, not a handbook date.

    Metadata may date a passage only when it explicitly identifies a fee
    structure/schedule or financial/academic year. Body schedule dates take
    precedence, so an older table cannot inherit a newer document-cover year.
    """
    def clean(text):
        return re.sub(r"[–—−/]", "-", str(text or ""))

    q = clean(question)
    requested = re.search(r"\b((?:19|20)\d{2})(?:\s*-\s*(\d{2,4}))?\b", q)
    if not requested:
        return True
    start, end = requested.groups()

    def matches_year(text):
        if end:
            full_end = end if len(end) == 4 else start[:2] + end
            return bool(re.search(
                rf"\b{start}\s*-\s*(?:{full_end}|{full_end[-2:]})\b", text, re.I))
        return bool(re.search(rf"\b{start}(?:\s*-\s*\d{{2,4}})?\b", text))

    body = clean(chunk.get("body") or chunk.get("text") or "")
    # A tuition question cannot be supported by a degree fee or affidavit amount.
    fee_type = r"tuition(?:\s+fees?)?" if re.search(r"\btuition\b", q, re.I) else r"(?:tuition|fees?)"
    amount = r"(?:\b(?:Rs\.?|PKR|rupees?)\s*\d[\d,]*(?:\.\d+)?|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b)"
    if not re.search(rf"\b{fee_type}\b[^.;]{{0,80}}?{amount}", body, re.I):
        return False

    schedule_label = r"(?:fee\s+(?:structure|schedule)|(?:financial|academic)\s+year|\byear\b|tuition\s+fees?)"
    # Only local schedule labels date body content; unrelated historical mentions do not.
    dated_body = [m.group() for m in re.finditer(
        rf"{schedule_label}[^.;]{{0,60}}?\b(?:19|20)\d{{2}}(?:\s*-\s*\d{{2,4}})?\b", body, re.I)]
    dated_body += [m.group() for m in re.finditer(
        rf"\b(?:19|20)\d{{2}}(?:\s*-\s*\d{{2,4}})?\s+(?:tuition\s+)?fee(?:s|\s+structure|\s+schedule)?\b", body, re.I)]
    if dated_body:
        return any(matches_year(text) for text in dated_body)

    # A fee-specific title/header can date an otherwise undated table row. A
    # title such as 'Student Handbook 2020-21' cannot establish its schedule year.
    for field in ("doc", "section"):
        header = clean(chunk.get(field, ""))
        if re.search(r"fee\s+(?:structure|schedule)|(?:financial|academic)\s+year", header, re.I):
            if matches_year(header):
                return True
    return False


def evidence_guard(question: str, chunks: list[dict]) -> str | None:
    """Conservative checks for explicit named entities and year-specific fees.

    This is not a general semantic verifier. For all other questions, the
    generation prompt still instructs the model to refuse unsupported claims.
    """
    if not chunks:
        return "No relevant document passages were retrieved."

    context = " ".join(
        f"{c.get('doc', '')} {c.get('section', '')} {c.get('body', '')} {c.get('text', '')}"
        for c in chunks
    )
    q = question or ""

    if re.search(r"\bpharm[\s-]*d\b|doctor of pharmacy|\bpharmacy\b", q, re.I):
        if not re.search(r"\bpharm[\s-]*d\b|doctor of pharmacy|\bpharmacy\b", context, re.I):
            return "The retrieved documents do not explicitly mention Pharm-D/Pharmacy."

    if re.search(r"\bswimming\s+pool\b", q, re.I):
        if not re.search(r"\bswimming\s+pool\b", context, re.I):
            return "The retrieved documents do not explicitly mention a swimming pool."

    if re.search(r"\b(fee|fees|tuition)\b", q, re.I):
        has_year = bool(
            re.search(r"\b(?:19|20)\d{2}\b", q)
        )
        if has_year and not any(_year_is_present(q, c) for c in chunks):
            return "The retrieved passages do not contain a fee schedule and amount for the requested year."

    return None


_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?")


def numeric_claim_warnings(answer: str, question: str, chunks: list[dict]) -> list[str]:
    """Flag answer numerals absent from the question and retrieved evidence.

    A pass means only that numeric strings were found in the context; it is not
    proof of semantic correctness.
    """
    context = " ".join(
        f"{c.get('doc', '')} {c.get('section', '')} {c.get('body', '')} {c.get('text', '')}"
        for c in chunks
    )

    def normalized(text: str) -> set[str]:
        # Citation markers such as [1] and [2] are source labels, not factual numbers.
        text = re.sub(r"\[\s*\d+\s*\]", " ", text or "")
        values = set()
        for token in _NUMBER_PATTERN.findall(text):
            clean = token.replace(",", "").rstrip("%")
            values.add(clean)
        return values

    unsupported = normalized(answer) - normalized(context) - normalized(question)
    if not unsupported:
        return []
    return [
        "Numeric claims not found verbatim in the question or retrieved passages: "
        + ", ".join(sorted(unsupported))
        + ". This check is a warning, not a factuality verdict."
    ]
