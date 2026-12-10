"""Embedding + vector search. Backends: SentenceTransformers or TF-IDF."""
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
            self._tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                lowercase=True,
                strip_accents="unicode",
            )
            self._tfidf.fit(texts)

    def encode(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if self.backend == "tfidf":
            if self._tfidf is None:
                raise RuntimeError("TF-IDF embedder is not fitted or loaded.")
            matrix = self._tfidf.transform(texts)
            arr = matrix.toarray().astype("float32")
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.maximum(norms, 1e-9)

        if self.is_e5:
            texts = [f"{kind}: {text}" for text in texts]
        return np.asarray(
            self._load_st().encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )


class Retriever:
    def __init__(self, chunks: list[dict], matrix: np.ndarray, embedder: Embedder):
        self.chunks = chunks
        self.matrix = np.asarray(matrix, dtype="float32")
        self.embedder = embedder
        self.by_id = {chunk["id"]: chunk for chunk in chunks}
        self._keyword_vectorizer = None
        self._keyword_matrix = None

        if len(self.chunks) != self.matrix.shape[0]:
            raise ValueError(
                f"Index mismatch: {len(self.chunks)} chunks but "
                f"{self.matrix.shape[0]} embedding rows."
            )
        if len(self.by_id) != len(self.chunks):
            raise ValueError("Duplicate chunk IDs found in the index.")

    @classmethod
    def build(cls, chunks: list[dict], embedder: Embedder | None = None):
        embedder = embedder or Embedder()
        texts = [c.get("text") or c.get("body") or "" for c in chunks]
        embedder.fit(texts)
        return cls(chunks, embedder.encode(texts, "passage"), embedder)

    def save(self, directory: Path = config.INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.matrix)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        meta = {"backend": self.embedder.backend, "model": self.embedder.model_name}
        (directory / "meta.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        if self.embedder.backend == "tfidf":
            with open(directory / "tfidf.pkl", "wb") as f:
                pickle.dump(self.embedder._tfidf, f)

    @classmethod
    def load(cls, directory: Path = config.INDEX_DIR):
        directory = Path(directory)
        required = ["meta.json", "chunks.jsonl", "embeddings.npy"]
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Index is incomplete at {directory}. Missing: {', '.join(missing)}"
            )

        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        embedder = Embedder(meta["backend"], meta["model"])

        if meta["backend"] == "tfidf":
            tfidf_path = directory / "tfidf.pkl"
            if not tfidf_path.is_file():
                raise FileNotFoundError(f"Missing TF-IDF vocabulary: {tfidf_path}")
            with open(tfidf_path, "rb") as f:
                embedder._tfidf = pickle.load(f)

        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]

        matrix = np.load(directory / "embeddings.npy", mmap_mode=None)
        return cls(chunks, matrix, embedder)

    def search(self, query: str, k: int | None = None,
               min_score: float | None = None) -> list[dict]:
        """V2.1 hybrid search; no premature dense-score rejection."""
        from .rag import retrieve
        return retrieve(self, query, k=k, min_score=min_score)
