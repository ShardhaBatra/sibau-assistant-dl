"""Backward-compatible import shim.

V2.1 retrieval is integrated directly into Retriever.search and pipeline.prepare.
Importing this module is no longer required to activate the improvements. The
legacy names below remain available to older Colab notebooks.
"""
from .rag import (
    RERANK_MODEL,
    RERANK_ENABLED as USE_RERANK,
    CANDIDATE_K as CANDIDATES,
    _get_reranker,
    expand_query,
    evidence_guard,
    numeric_claim_warnings,
)

__all__ = [
    "RERANK_MODEL",
    "USE_RERANK",
    "CANDIDATES",
    "_get_reranker",
    "expand_query",
    "evidence_guard",
    "numeric_claim_warnings",
]
