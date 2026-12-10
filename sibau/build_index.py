"""Embed all chunks and save the vector index.   Usage: python -m sibau.build_index"""
import argparse
import json
from pathlib import Path

from . import config
from .retriever import Embedder, Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=config.INDEX_DIR)
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(a.dir / "chunks.jsonl", encoding="utf-8")]
    print(f"Embedding {len(chunks)} chunks with backend={config.EMBED_BACKEND} ...")
    Retriever.build(chunks, Embedder()).save(a.dir)
    print(f"Index saved to {a.dir}. Try: python -m sibau.pipeline \"your question\"")


if __name__ == "__main__":
    main()
