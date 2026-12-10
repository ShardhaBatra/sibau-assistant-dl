"""Read-only index/benchmark diagnostics; writes reports, never rebuilds the index.

Run: .venv311/Scripts/python.exe -m evaluation.audit_index_benchmark
Reference-assisted lexical candidates are for evidence discovery, NOT retrieval scores.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/index_benchmark_audit")
    args = parser.parse_args()
    directory = ROOT / "index"
    chunks = read_jsonl((directory / "chunks.jsonl").read_text(encoding="utf-8"))
    matrix = np.load(directory / "embeddings.npy", mmap_mode="r")
    by_id = {c["id"]: c for c in chunks}
    norms = np.linalg.norm(matrix, axis=1) if matrix.ndim == 2 else np.array([])
    body_groups = collections.defaultdict(list)
    for chunk in chunks:
        body_groups[" ".join(chunk.get("body", "").lower().split())].append(chunk["id"])
    health = {
        "chunks": len(chunks), "unique_ids": len(by_id),
        "documents": len({c["doc"] for c in chunks}),
        "embedding_shape": list(matrix.shape), "embedding_dtype": str(matrix.dtype),
        "finite_values": bool(np.isfinite(matrix).all()),
        "norm_min": float(norms.min()) if norms.size else None,
        "norm_max": float(norms.max()) if norms.size else None,
        "zero_vectors": int((norms == 0).sum()),
        "empty_bodies": [c["id"] for c in chunks if not c.get("body", "").strip()],
        "short_bodies_under_30_words": sum(len(c.get("body", "").split()) < 30 for c in chunks),
        "duplicate_normalized_bodies": [ids for ids in body_groups.values() if len(ids) > 1],
        "missing_fields": {key: sum(key not in c for c in chunks)
                           for key in ("id", "doc", "section", "page", "body", "text")},
        "metadata": json.loads((directory / "meta.json").read_text(encoding="utf-8")),
        "sha256": {name: digest(directory / name)
                   for name in ("chunks.jsonl", "embeddings.npy", "meta.json")},
        "limitation": "Counts and norms do not establish text-to-embedding row correspondence.",
    }
    with zipfile.ZipFile(ROOT / "updated/sibau_phase1_audit_files.zip") as archive:
        benchmark = read_jsonl(archive.read("sibau_english_52_question_benchmark.jsonl").decode("utf-8-sig"))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    lexical = vectorizer.fit_transform([c["text"] for c in chunks])
    mapping = json.loads((ROOT / "evaluation/local_verified_evidence.json").read_text(encoding="utf-8"))
    discoveries = []
    for question in benchmark:
        ids = question["original_reference_chunk_ids_unverified"]
        scores = (lexical @ vectorizer.transform([
            question["question"] + " " + question["reference_answer"]
        ]).T).toarray().ravel()
        candidates = np.argsort(-scores)[:8] if question["answerable"] else []
        discoveries.append({
            **question,
            "original_evidence": [by_id.get(cid, {"id": cid, "missing": True}) for cid in ids],
            "existing_local_mapping": [by_id[cid] for cid in mapping["questions"].get(question["id"], [])],
            "reference_assisted_discovery_candidates": [chunks[int(i)] for i in candidates],
        })
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "index_health.json").write_text(json.dumps(health, indent=2), encoding="utf-8")
    (args.output / "benchmark_evidence_discovery.json").write_text(
        json.dumps(discoveries, indent=2, ensure_ascii=False), encoding="utf-8")
    review_path = ROOT / "evaluation/benchmark_review_decisions.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if review["reviewed_index_sha256"] != health["sha256"]:
        raise SystemExit("Index fingerprint changed; evidence decisions require a new content review.")
    if set(review["questions"]) != {q["id"] for q in benchmark}:
        raise SystemExit("Review decisions must cover the exact benchmark question IDs.")
    aliases = review["source_aliases"]
    audited = []
    csv_rows = []
    for question in benchmark:
        qid = question["id"]
        decision = review["questions"][qid]
        source_ids = []
        for short_id in decision["sources"]:
            alias, suffix = short_id.split(":")
            cid = aliases[alias] + "-" + suffix
            if cid not in by_id:
                raise SystemExit(f"Reviewed source missing: {qid}: {cid}")
            source_ids.append(cid)
        if bool(source_ids) != question["answerable"]:
            raise SystemExit(f"Answerability/source inconsistency: {qid}")
        original_status = (
            "not_applicable" if not question["answerable"] else
            "sufficient_support_present" if qid in review["original_evidence_complete"] else
            "partial_support_only" if qid in review["original_evidence_partial"] else
            "no_direct_support_for_answer"
        )
        reference_status = decision.get("reference_status", "text_supported")
        record = {
            **question,
            "reviewed_source_ids": source_ids,
            "reviewed_source_body_sha256": {
                cid: hashlib.sha256(by_id[cid]["body"].encode("utf-8")).hexdigest()
                for cid in source_ids
            },
            "original_evidence_review": original_status,
            "reference_review": reference_status,
            "audit_notes": decision["notes"],
            "review_scope": review["scope"],
            "index_sha256": health["sha256"],
        }
        audited.append(record)
        csv_rows.append({
            "id": qid, "question": question["question"], "answerable": question["answerable"],
            "original_evidence_review": original_status, "reference_review": reference_status,
            "original_ids": "; ".join(question["original_reference_chunk_ids_unverified"]),
            "reviewed_source_ids": "; ".join(source_ids), "audit_notes": decision["notes"],
        })
    (args.output / "reviewed_benchmark.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in audited), encoding="utf-8")
    with (args.output / "evidence_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    normalized = lambda text: " ".join(__import__("re").sub(r"\W+", " ", text.lower()).split())
    split_overlap = {}
    for split in ("train_qa", "val_qa", "test_qa"):
        rows = read_jsonl((ROOT / f"data/qa/sft/{split}.jsonl").read_text(encoding="utf-8"))
        split_questions = {normalized(row["question"]) for row in rows}
        split_overlap[split] = [q["id"] for q in benchmark if normalized(q["question"]) in split_questions]
    summary = {
        "questions": len(audited), "answerable": sum(q["answerable"] for q in audited),
        "original_evidence_status_counts": dict(collections.Counter(q["original_evidence_review"] for q in audited)),
        "reference_review_counts": dict(collections.Counter(q["reference_review"] for q in audited)),
        "original_reference_count": sum(len(q["original_reference_chunk_ids_unverified"]) for q in benchmark),
        "original_reference_ids_missing": [cid for q in benchmark for cid in q["original_reference_chunk_ids_unverified"] if cid not in by_id],
        "existing_local_mapping_questions": len(mapping["questions"]),
        "benchmark_split_exact_question_overlap": split_overlap,
        "scope": review["scope"],
    }
    (args.output / "benchmark_review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(health, indent=2))
    print("Benchmark:", len(benchmark), "questions; answerable:", sum(q["answerable"] for q in benchmark))
    print("Existing local mapping coverage:", len(set(mapping["questions"]) & {q["id"] for q in benchmark}))
    print("Reports:", args.output)
    print("Evidence review:", json.dumps(summary["original_evidence_status_counts"]))
    print("Reference review:", json.dumps(summary["reference_review_counts"]))


if __name__ == "__main__":
    main()
