"""Validate that local chunks and embeddings form one consistent index.

Run from the repository root:
    python -m scripts.validate_index
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from sibau import config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    directory = Path(config.INDEX_DIR)
    chunks_path = directory / "chunks.jsonl"
    embeddings_path = directory / "embeddings.npy"
    meta_path = directory / "meta.json"

    for path in (chunks_path, embeddings_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing index component: {path}")

    with chunks_path.open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream if line.strip()]

    ids = [chunk["id"] for chunk in chunks]
    matrix = np.load(embeddings_path, mmap_mode="r")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    print("Index directory:", directory)
    print("Embedding backend:", meta.get("backend"))
    print("Embedding model:", meta.get("model"))
    print("Chunks:", len(chunks))
    print("Unique IDs:", len(set(ids)))
    print("Embedding shape:", matrix.shape)
    print("Aligned:", len(chunks) == matrix.shape[0])
    print("Chunks SHA256:", sha256(chunks_path))
    print("Embeddings SHA256:", sha256(embeddings_path))
    print("Metadata SHA256:", sha256(meta_path))

    if len(set(ids)) != len(ids):
        raise SystemExit("FAILED: duplicate chunk IDs")
    if len(chunks) != matrix.shape[0]:
        raise SystemExit("FAILED: chunk and embedding counts differ")
    if matrix.ndim != 2:
        raise SystemExit("FAILED: embeddings must be a 2D matrix")

    print("\nINDEX VALIDATION PASSED")


if __name__ == "__main__":
    main()
