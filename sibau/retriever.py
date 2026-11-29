"""Embedding + vector search. Backends: sentence-transformers (real) or TF-IDF (tests/offline)."""
import json
import pickle
from pathlib import Path

import numpy as np

from . import config


class Embedder:
    def __init__(self, backend: str | None = None, model: str | None = None):
        self.backend = backend or config.EMBED_BACKEND
        self.model_name = model or config.EMBED_MODEL
        self._st = None
        self._tfidf = None

    @property
    def is_e5(self) -> bool:
        return "e5" in self.model_name.lower()

    def _load_st(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.model_name)
        return self._st

    def fit(self, texts: list[str]):
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
            self._tfidf.fit(texts)

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if self.backend == "tfidf":
            m = self._tfidf.transform(texts)
            arr = m.toarray().astype("float32")
            n = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.maximum(n, 1e-9)
        if self.is_e5:
            texts = [f"{kind}: {t}" for t in texts]
        return np.asarray(self._load_st().encode(texts, normalize_embeddings=True,
                                                 show_progress_bar=False), dtype="float32")


class Retriever:
    def __init__(self, chunks: list[dict], matrix: np.ndarray, embedder: Embedder):
        self.chunks, self.matrix, self.embedder = chunks, matrix, embedder
        self.by_id = {c["id"]: c for c in chunks}

    # ---- build / save / load -------------------------------------------
    @classmethod
    def build(cls, chunks: list[dict], embedder: Embedder | None = None):
        embedder = embedder or Embedder()
        texts = [c["text"] for c in chunks]
        embedder.fit(texts)
        return cls(chunks, embedder.encode(texts, "passage"), embedder)

    def save(self, directory: Path = config.INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.matrix)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        meta = {"backend": self.embedder.backend, "model": self.embedder.model_name}
        (directory / "meta.json").write_text(json.dumps(meta))
        if self.embedder.backend == "tfidf":
            with open(directory / "tfidf.pkl", "wb") as f:
                pickle.dump(self.embedder._tfidf, f)

    @classmethod
    def load(cls, directory: Path = config.INDEX_DIR):
        meta = json.loads((directory / "meta.json").read_text())
        emb = Embedder(meta["backend"], meta["model"])
        if meta["backend"] == "tfidf":
            with open(directory / "tfidf.pkl", "rb") as f:
                emb._tfidf = pickle.load(f)
        chunks = [json.loads(l) for l in open(directory / "chunks.jsonl", encoding="utf-8")]
        return cls(chunks, np.load(directory / "embeddings.npy"), emb)

    # ---- search ----------------------------------------------------------
    def search(self, query: str, k: int | None = None, min_score: float | None = None) -> list[dict]:
        k = k or config.TOP_K
        min_score = config.MIN_SCORE if min_score is None else min_score
        q = self.embedder.encode([query], "query")[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order if scores[i] >= min_score]
