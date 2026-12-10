"""Build the active English regression benchmark from version-bound evidence review.

Keeps the archived benchmark and training/test data intact. Corrected records use
the familiar answer/chunk_ids fields as well as explicit provenance and reference.
"""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "evaluation/benchmarks/english_52_v2.jsonl"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    review = json.loads((ROOT / "evaluation/benchmark_review_decisions.json").read_text(encoding="utf-8"))
    corrections = json.loads((ROOT / "evaluation/benchmark_reference_corrections.json").read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in (ROOT / "index/chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {c["id"]: c for c in chunks}
    actual = {name: sha256(ROOT / "index" / name) for name in review["reviewed_index_sha256"]}
    if actual != review["reviewed_index_sha256"]:
        raise ValueError("Index changed since evidence review; re-audit before rebuilding benchmark.")
    with zipfile.ZipFile(ROOT / "updated/sibau_phase1_audit_files.zip") as archive:
        raw = archive.read("sibau_english_52_question_benchmark.jsonl")
    old = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    flagged = {qid for qid, r in review["questions"].items()
               if r.get("reference_status", "text_supported") not in ("text_supported", "corpus_limited_refusal")}
    if set(corrections) != flagged or len(flagged) != 12:
        raise ValueError("Corrections must cover exactly the 12 flagged references.")
    rows = []
    mapping = {}
    for original in old:
        qid = original["id"]
        decision = review["questions"][qid]
        ids = []
        for short in decision["sources"]:
            prefix, suffix = short.split(":")
            ids.append(review["source_aliases"][prefix] + "-" + suffix)
        answer = corrections.get(qid, original["reference_answer"])
        row = {
            "id": qid, "question": original["question"], "answerable": original["answerable"],
            "lang": "en", "answer": answer, "reference_answer": answer, "chunk_ids": ids,
            "original_reference_answer": original["reference_answer"],
            "original_chunk_ids": original["original_reference_chunk_ids_unverified"],
            "reference_corrected": qid in corrections,
            "reference_resolution": "qualified_to_extracted_evidence" if qid in corrections else "reviewed_text_supported",
            "evidence_body_sha256": {cid: hashlib.sha256(by_id[cid]["body"].encode()).hexdigest() for cid in ids},
            "index_sha256": actual, "audit_notes": decision["notes"],
            "question_group": "undergraduate_admission_cost" if qid in ("q004", "q005") else qid,
            "evaluation_role": "development_regression",
        }
        rows.append(row)
        if ids:
            mapping[qid] = ids
    BENCHMARK.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # Preserve the old map's schema while expanding coverage to every answerable case.
    local = {"index": {"expected_chunks": len(chunks), "embedding_model": "intfloat/multilingual-e5-small",
                       "sha256": actual, "note": "Current 1,190-chunk evidence; see versioned English benchmark for qualified references."},
             "questions": mapping,
             "evidence_body_sha256": {cid: hashlib.sha256(by_id[cid]["body"].encode()).hexdigest()
                                      for ids in mapping.values() for cid in ids}}
    (ROOT / "evaluation/local_verified_evidence.json").write_text(json.dumps(local, indent=2), encoding="utf-8")
    manifest = {"benchmark": BENCHMARK.name, "benchmark_sha256": sha256(BENCHMARK),
                "archived_input_sha256": hashlib.sha256(raw).hexdigest(), "questions": len(rows),
                "answerable": sum(r["answerable"] for r in rows), "reference_corrections": sorted(corrections),
                "index_sha256": actual, "role": "development/regression; not an untouched held-out test",
                "scope": "References qualified to extracted text; original ambiguities remain explicit."}
    BENCHMARK.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {BENCHMARK}: {len(rows)} questions, {len(mapping)} evidence mappings, {len(corrections)} corrected references.")


if __name__ == "__main__":
    main()
