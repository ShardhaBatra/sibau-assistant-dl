"""Model-free, fictional-data demo. Never overwrites the real university index."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / ".runtime" / "demo"
os.environ["SIBAU_LLM_BACKEND"] = "mock"
os.environ["SIBAU_EMBED_BACKEND"] = "tfidf"
os.environ["SIBAU_RERANK"] = "0"
os.environ["SIBAU_DB_PATH"] = str(DEMO / "demo.db")
os.environ["SIBAU_INDEX_DIR"] = str(DEMO / "index")


def main():
    from sibau.ingest import build_chunks
    from sibau.retriever import Embedder, Retriever
    import uvicorn
    Retriever.build(build_chunks(ROOT / "data/sample", 250, 40), Embedder("tfidf")).save(DEMO / "index")
    print("FICTIONAL SAMPLE DATA + MOCK MODEL: application demo only; not university advice.", flush=True)
    uvicorn.run("backend.main:app", host="127.0.0.1", port=int(os.getenv("SIBAU_DEMO_PORT", "8000")))


if __name__ == "__main__":
    main()
