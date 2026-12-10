"""Question-only production retrieval on the versioned English regression set.

No LLM generation and no reference-assisted retrieval. Reports canonical-ID
coverage, not semantic answer accuracy; alternative equivalent sources can make
these scores conservative. Requires real ST and BGE rather than silent fallback.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "evaluation/benchmarks/english_52_v2.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/retrieval_benchmark_v2")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    torch.set_num_threads(4)
    from sibau import config, pipeline, rag

    questions = read_rows(args.benchmark)
    for name, expected in questions[0]["index_sha256"].items():
        if digest(config.INDEX_DIR / name) != expected:
            raise ValueError(f"Benchmark index mismatch: {name}")
    if not rag.RERANK_ENABLED:
        raise RuntimeError("Production BGE reranking is disabled; enable it before this benchmark.")
    run = {
        "benchmark_sha256": digest(args.benchmark), "index_sha256": questions[0]["index_sha256"],
        "code_sha256": {name: digest(ROOT / name) for name in ("sibau/rag.py", "sibau/retriever.py", "evaluation/run_retrieval_benchmark.py")},
        "top_k": config.TOP_K, "candidate_k": rag.CANDIDATE_K, "reranker": rag.RERANK_MODEL,
        "rerank_batch_size": rag.RERANK_BATCH_SIZE, "offline": True,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "sentence-transformers", "numpy")},
        "role": "development/regression; previously tuned questions",
        "metric_scope": "canonical evidence-ID coverage and guard decisions, not generated-answer correctness",
    }
    signature = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    progress = args.output / "results.jsonl"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise RuntimeError("Run inputs changed; choose a new --output directory.")
    manifest_path.write_text(json.dumps({**run, "signature": signature}, indent=2), encoding="utf-8")
    completed = {r["id"]: r for r in read_rows(progress)} if progress.exists() else {}
    print("Loading production retriever and cached BGE reranker offline...", flush=True)
    retriever = pipeline.get_retriever()
    if retriever.embedder.backend != "st":
        raise RuntimeError("Expected the real SentenceTransformers index.")
    if rag._get_reranker() is None:
        raise RuntimeError(f"BGE unavailable; refusing to report fallback scores: {rag._reranker_error}")
    # Only the question is passed to retrieval. References/IDs are used below for scoring.
    with progress.open("a", encoding="utf-8") as stream:
        for number, question in enumerate(questions, 1):
            if question["id"] in completed:
                continue
            start = time.perf_counter()
            selected = retriever.search(question["question"], k=config.TOP_K)
            if selected and any(c.get("rerank_score") is None for c in selected):
                raise RuntimeError("Reranking fell back; run invalid, no score recorded.")
            reason = rag.evidence_guard(question["question"], selected)
            ids = [c["id"] for c in selected]
            gold = set(question["chunk_ids"])
            found = gold & set(ids)
            row = {
                "id": question["id"], "question": question["question"], "answerable": question["answerable"],
                "retrieved_ids": ids, "canonical_evidence_ids": question["chunk_ids"],
                "hit_at_1": bool(gold & set(ids[:1])) if gold else None,
                "hit_at_5": bool(found) if gold else None,
                "canonical_bundle_at_5": gold <= set(ids) if gold else None,
                "canonical_recall_at_5": len(found) / len(gold) if gold else None,
                "missing_canonical_ids": sorted(gold - set(ids)),
                "guard_refused": reason is not None, "guard_reason": reason,
                "latency_s": round(time.perf_counter() - start, 3),
                "sources": [{"id": c["id"], "dense_score": c["score"], "rerank_score": c["rerank_score"]} for c in selected],
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            completed[row["id"]] = row
            print(f"[{number:02}/{len(questions)}] {row['id']} hit@5={row['hit_at_5']} bundle={row['canonical_bundle_at_5']} guard_refused={row['guard_refused']} {row['latency_s']}s", flush=True)
    results = [completed[q["id"]] for q in questions]
    answerable = [r for r in results if r["answerable"]]
    negative = [r for r in results if not r["answerable"]]
    summary = {
        "questions": len(results), "answerable": len(answerable), "unanswerable": len(negative),
        "canonical_hit_at_1": sum(r["hit_at_1"] for r in answerable) / len(answerable),
        "canonical_hit_at_5": sum(r["hit_at_5"] for r in answerable) / len(answerable),
        "canonical_bundle_at_5": sum(r["canonical_bundle_at_5"] for r in answerable) / len(answerable),
        "mean_canonical_recall_at_5": sum(r["canonical_recall_at_5"] for r in answerable) / len(answerable),
        "unanswerable_guard_refusals": sum(r["guard_refused"] for r in negative),
        "answerable_guard_refusals": sum(r["guard_refused"] for r in answerable),
        "mean_latency_s": sum(r["latency_s"] for r in results) / len(results),
        "no_canonical_hit": [r["id"] for r in answerable if not r["hit_at_5"]],
        "incomplete_canonical_bundle": [r["id"] for r in answerable if not r["canonical_bundle_at_5"]],
        "limitation": run["metric_scope"] + "; mappings are not exhaustive alternatives, and some bundles include supplementary passages.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
