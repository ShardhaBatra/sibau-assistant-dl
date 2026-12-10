"""Regression checks for the stale-ID and lost-condition failures found in audit."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows():
    return {r["id"]: r for r in (
        json.loads(line) for line in (ROOT / "evaluation/benchmarks/english_52_v2.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip())}


def test_corrected_benchmark_binds_evidence_to_passage_text():
    chunks = {c["id"]: c for c in (
        json.loads(line) for line in (ROOT / "index/chunks.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip())}
    data = rows()
    assert len(data) == 52
    assert sum(r["answerable"] for r in data.values()) == 48
    for row in data.values():
        assert bool(row["chunk_ids"]) == row["answerable"]
        for cid in row["chunk_ids"]:
            assert hashlib.sha256(chunks[cid]["body"].encode()).hexdigest() == row["evidence_body_sha256"][cid]
    assert data["q062"]["chunk_ids"] == ["examinationsregulations_2024-0026"]
    assert data["q456"]["chunk_ids"] == ["hec_policy_for_students_with_disabilities-0033"]


def test_all_twelve_flagged_references_are_corrected_without_hiding_originals():
    data = rows()
    expected = {"q360", "q370", "q356", "q282", "q145", "q152", "q155", "q157", "q121", "q077", "q062", "q087"}
    assert {qid for qid, row in data.items() if row["reference_corrected"]} == expected
    assert all(data[qid]["answer"] != data[qid]["original_reference_answer"] for qid in expected)
    assert "except" in data["q062"]["answer"] and "CMS-ID" in data["q062"]["answer"]
    assert "may" in data["q152"]["answer"] and "proposed" in data["q152"]["answer"]
    assert "IBA Karachi" in data["q356"]["answer"]
    assert "20/25 out of 40/50" in data["q370"]["answer"]
    assert "exactly 2.5" in data["q282"]["answer"]
