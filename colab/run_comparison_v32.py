"""Compare frozen V3.1 and V3.2 in Colab; no answer-generating LLM."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    return {
        "questions": len(rows), "answerable": len(answerable),
        "hit_at_1_count": sum(r["hit_at_1"] for r in answerable),
        "hit_at_5_count": sum(r["hit_at_5"] for r in answerable),
        "full_bundle_at_5_count": sum(r["full_bundle_at_5"] for r in answerable),
        "hit_at_5_pct": round(100 * sum(r["hit_at_5"] for r in answerable) / len(answerable), 2),
        "full_bundle_at_5_pct": round(100 * sum(r["full_bundle_at_5"] for r in answerable) / len(answerable), 2),
        "mean_evidence_recall_pct": round(100 * sum(r["evidence_recall"] for r in answerable) / len(answerable), 2),
        "unanswerable_refused": sum(r["guard_refused"] for r in negative),
        "answerable_refused": sum(r["guard_refused"] for r in answerable),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 3),
        "no_hit": [r["id"] for r in answerable if not r["hit_at_5"]],
        "incomplete_bundle": [r["id"] for r in answerable if not r["full_bundle_at_5"]],
    }


def main():
    package_manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text())
    for name, expected in package_manifest.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Package checksum mismatch: {name}")
    # Child-process environment: existing notebook imports/model objects are not patched.
    os.environ["SIBAU_INDEX_DIR"] = str(ROOT / "index")
    os.environ["SIBAU_EMBED_BACKEND"] = "st"
    os.environ["SIBAU_EMBED_MODEL"] = "intfloat/multilingual-e5-small"
    os.environ["SIBAU_RERANK"] = "1"
    os.environ["SIBAU_CANDIDATES"] = "20"
    os.environ["SIBAU_RERANK_BATCH_SIZE"] = "4"
    os.environ["SIBAU_RERANK_MODEL"] = "BAAI/bge-reranker-v2-m3"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(ROOT))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select Runtime > Change runtime type > T4 GPU in Colab, then rerun the cell.")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    from sibau_colab import rag
    from sibau_v31 import rag as rag_v31
    from sibau_colab.retriever import Retriever

    benchmark_path = ROOT / "english_52_v2.jsonl"
    questions = read_rows(benchmark_path)
    for name, expected in questions[0]["index_sha256"].items():
        if digest(ROOT / "index" / name) != expected:
            raise RuntimeError(f"Wrong index version: {name}. Use the unchanged files in the bundle.")
    if len(questions) != 52 or sum(q["answerable"] for q in questions) != 48:
        raise RuntimeError("Expected corrected 52-question English benchmark.")
    # Drive persistence when already mounted, otherwise local runtime storage.
    drive = Path("/content/drive/MyDrive")
    output = (drive / "sibau/evaluation/retrieval_v32_comparison") if drive.is_dir() else ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "benchmark_sha256": digest(benchmark_path), "index_sha256": questions[0]["index_sha256"],
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for package in ("sibau_colab", "sibau_v31")
                        for p in sorted((ROOT / package).glob("*.py"))},
        "runner_sha256": digest(Path(__file__)), "gpu": torch.cuda.get_device_name(0),
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "sentence-transformers", "numpy")},
        "top_k": 5, "candidate_k": 20, "rerank_batch_size": 4,
        "embed_model": "intfloat/multilingual-e5-small", "rerank_model": rag.RERANK_MODEL,
        "scope": "Development/regression, canonical IDs, question-only retrieval. Not LLM answer accuracy.",
    }
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["signature"] != signature:
        raise RuntimeError(f"Saved run uses different inputs/environment. Rename {output} to preserve it, then rerun.")
    manifest_path.write_text(json.dumps({**manifest, "signature": signature}, indent=2), encoding="utf-8")
    print("GPU:", manifest["gpu"], "| questions: 52 | no Qwen/LoRA model loaded", flush=True)
    print("Loading E5 and BGE once; V3.1 and V3.2 share these same model objects...", flush=True)
    retriever = Retriever.load(ROOT / "index")
    reranker = rag._get_reranker()
    if reranker is None:
        raise RuntimeError(f"BGE failed to load: {rag._reranker_error}")
    rag_v31._reranker = reranker
    retriever.embedder.encode(["warm-up retrieval"], "query")
    reranker.predict([("warm-up retrieval", "A university document.")], show_progress_bar=False)

    results = {}
    for label, implementation in (("related_v31", rag_v31), ("related_v32", rag)):
        path = output / f"{label}.jsonl"
        completed = {r["id"]: r for r in read_rows(path)} if path.exists() else {}
        with path.open("a", encoding="utf-8") as stream:
            for number, question in enumerate(questions, 1):
                if question["id"] in completed:
                    continue
                started = time.perf_counter()
                # Only this question string enters retrieval. Gold IDs are used for scoring below.
                chunks = implementation.retrieve(retriever, question["question"], k=5)
                if chunks and any(c.get("rerank_score") is None for c in chunks):
                    raise RuntimeError("Reranking fell back; results will not be reported as BGE results.")
                guard_reason = implementation.evidence_guard(question["question"], chunks)
                ids = [c["id"] for c in chunks]
                gold = set(question["chunk_ids"])
                found = gold & set(ids)
                row = {
                    "id": question["id"], "question": question["question"], "answerable": question["answerable"],
                    "retrieved_ids": ids, "expected_ids": question["chunk_ids"],
                    "hit_at_1": bool(gold & set(ids[:1])) if gold else None,
                    "hit_at_5": bool(found) if gold else None,
                    "full_bundle_at_5": gold <= set(ids) if gold else None,
                    "evidence_recall": len(found) / len(gold) if gold else None,
                    "missing_ids": sorted(gold - set(ids)), "guard_refused": guard_reason is not None,
                    "guard_reason": guard_reason, "latency_s": round(time.perf_counter() - started, 3),
                    "sources": [{"id": c["id"], "score": c["score"], "rerank_score": c["rerank_score"],
                                 "context_role": c.get("context_role", "reranked")} for c in chunks],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                completed[row["id"]] = row
                if number % 10 == 0 or number == len(questions):
                    print(f"{label}: {number}/52 completed", flush=True)
        results[label] = [completed[q["id"]] for q in questions]
    comparison = {label: summarize(rows) for label, rows in results.items()}
    comparison["changes"] = {}
    for before_label, after_label in (("related_v31", "related_v32"),):
        before, after = results[before_label], results[after_label]
        comparison["changes"][f"{after_label}_vs_{before_label}"] = {
            "new_top1_hits": [b["id"] for a, b in zip(before, after) if b["answerable"] and not a["hit_at_1"] and b["hit_at_1"]],
            "lost_top1_hits": [b["id"] for a, b in zip(before, after) if b["answerable"] and a["hit_at_1"] and not b["hit_at_1"]],
            "changed_rankings": [b["id"] for a, b in zip(before, after) if a["retrieved_ids"] != b["retrieved_ids"]],
            "new_hits": [b["id"] for a, b in zip(before, after) if b["answerable"] and not a["hit_at_5"] and b["hit_at_5"]],
            "lost_hits": [b["id"] for a, b in zip(before, after) if b["answerable"] and a["hit_at_5"] and not b["hit_at_5"]],
            "new_complete_bundles": [b["id"] for a, b in zip(before, after) if b["answerable"] and not a["full_bundle_at_5"] and b["full_bundle_at_5"]],
            "lost_complete_bundles": [b["id"] for a, b in zip(before, after) if b["answerable"] and a["full_bundle_at_5"] and not b["full_bundle_at_5"]],
        }
    comparison["limitation"] = manifest["scope"] + " Equivalent passages can still cause strict canonical misses."
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    archive_path = ROOT / "comparison_v32_results.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output.glob("*"):
            if path.is_file():
                archive.write(path, path.name)
    print("\n=== PASTE THIS COMPARISON BACK IN CHAT ===", flush=True)
    print("Version       Hit@1   Hit@5   Full bundle   Refused negative/positive   Mean seconds", flush=True)
    for label in results:
        s = comparison[label]
        print(f"{label:13} {s['hit_at_1_count']:2}/48   {s['hit_at_5_count']:2}/48   {s['full_bundle_at_5_count']:2}/48"
              f"          {s['unanswerable_refused']}/4, {s['answerable_refused']}/48                 {s['mean_latency_s']}", flush=True)
    print(json.dumps(comparison["changes"], indent=2), flush=True)
    print("Full metrics and per-question results are in the downloaded ZIP.", flush=True)
    print("=== END COMPARISON ===", flush=True)
    print("Results ZIP:", archive_path, flush=True)


if __name__ == "__main__":
    main()
