"""Question-only dense/hybrid/candidate-union diagnostic before BGE reranking."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import numpy as np
    from sibau.retriever import Retriever
    from sibau import rag, config
    torch.set_num_threads(2)
    benchmark = ROOT / "evaluation/benchmarks/english_52_v2.jsonl"
    questions = [json.loads(line) for line in benchmark.read_text(encoding="utf-8").splitlines() if line.strip()]
    retriever = Retriever.load(config.INDEX_DIR)
    expanded = [rag.expand_query(q["question"]) for q in questions]
    vectors = retriever.embedder.encode(expanded, "query")
    vectorizer, lexical = rag._keyword_matrix(retriever)
    rows = []
    for question, qvec, query in zip(questions, vectors, expanded):
        dense = retriever.matrix @ qvec
        sparse = (lexical @ vectorizer.transform([query]).T).toarray().ravel()
        hybrid = rag._zscore(dense) + 0.5 * rag._zscore(sparse)
        d = np.argsort(-dense)[:rag.CANDIDATE_K]
        s = np.argsort(-sparse)[:rag.CANDIDATE_K]
        union = set(d.tolist()) | set(s.tolist())
        ids = lambda indices: [retriever.chunks[int(i)]["id"] for i in indices]
        gold = set(question["chunk_ids"])
        candidates = set(ids(union))
        hybrid_top = ids(np.argsort(-hybrid)[:config.TOP_K])
        dense_top = ids(d[:config.TOP_K])
        rows.append({
            "id": question["id"], "answerable": question["answerable"],
            "dense_top5": dense_top, "hybrid_top5": hybrid_top,
            "union_candidate_ids": ids(sorted(union)),
            "canonical_hit_dense5": bool(gold & set(dense_top)) if gold else None,
            "canonical_hit_hybrid5": bool(gold & set(hybrid_top)) if gold else None,
            "canonical_hit_union": bool(gold & candidates) if gold else None,
            "canonical_bundle_union": gold <= candidates if gold else None,
            "missing_from_union": sorted(gold - candidates),
        })
    answerable = [row for row in rows if row["answerable"]]
    summary = {"answerable": len(answerable),
               "dense_hit5": sum(r["canonical_hit_dense5"] for r in answerable),
               "hybrid_hit5": sum(r["canonical_hit_hybrid5"] for r in answerable),
               "union_hit": sum(r["canonical_hit_union"] for r in answerable),
               "union_complete_bundle": sum(r["canonical_bundle_union"] for r in answerable),
               "scope": "Question-only candidate-stage diagnostic, canonical IDs, no BGE or LLM."}
    output = ROOT / "evaluation/retrieval_benchmark_v2/first_stage_diagnostic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "results": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
