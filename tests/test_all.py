import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sibau import config, pipeline
from sibau.ingest import build_chunks, is_heading
from sibau.prompts import REFUSAL, is_refusal
from sibau.retriever import Embedder, Retriever

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def chunks():
    return build_chunks(ROOT / "data" / "sample", 250, 40)


@pytest.fixture(scope="module")
def retriever(chunks):
    r = Retriever.build(chunks, Embedder("tfidf"))
    pipeline.set_retriever(r)
    return r


def test_heading_detection():
    assert is_heading("Section 1: Attendance")
    assert is_heading("2.1 Examination Rules")
    assert not is_heading("Students must attend classes.")


def test_chunks_have_metadata(chunks):
    assert len(chunks) >= 4
    assert all(c["id"] and c["section"] and c["body"] for c in chunks)
    assert any("Attendance" in c["section"] for c in chunks)


def test_retrieval_finds_attendance(retriever):
    hits = retriever.search("minimum attendance for final exam", min_score=0.05)
    assert "Attendance" in hits[0]["section"]


def test_save_load_roundtrip(retriever, tmp_path):
    retriever.save(tmp_path)
    r2 = Retriever.load(tmp_path)
    assert r2.search("late fee fine", min_score=0.05)[0]["id"] == retriever.search("late fee fine", min_score=0.05)[0]["id"]


def test_pipeline_modes(retriever):
    r = pipeline.answer("minimum attendance for final exam", "D")
    assert r["sources"] and not r["refused"] and "75%" in r["answer"]
    assert pipeline.answer("minimum attendance for final exam", "A")["sources"] == []


def test_guardrail_refuses_unrelated(retriever):
    r = pipeline.answer("zzz qqq xylophone", "D")
    assert r["refused"] and r["answer"] == REFUSAL and r["sources"] == []


def test_is_refusal():
    assert is_refusal(REFUSAL) and not is_refusal("You need 75% attendance.")


def test_sft_split_no_leakage(tmp_path, chunks):
    from scripts.build_sft_data import load_jsonl, split_groups
    rows = load_jsonl(ROOT / "data" / "sample" / "sample_qa.jsonl")
    parts = split_groups(rows, 0.1, 0.2, 1)
    g = {k: {r["group"] for r in v} for k, v in parts.items()}
    assert not (g["train"] & g["test"]) and not (g["train"] & g["val"]) and not (g["val"] & g["test"])
    assert sum(len(v) for v in parts.values()) == len(rows)


def test_sft_examples_format(chunks):
    from scripts.build_sft_data import load_jsonl, to_examples
    rows = load_jsonl(ROOT / "data" / "sample" / "sample_qa.jsonl")
    ex = to_examples(rows, {c["id"]: c for c in chunks})
    assert all(e["messages"][-1]["role"] == "assistant" for e in ex)
    assert any("Context:" in e["messages"][1]["content"] for e in ex)


def test_api(retriever, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    from backend.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert set(c.get("/modes").json()) == set("ABCD")
        r = c.post("/chat", json={"question": "minimum attendance for final exam", "mode": "D"}).json()
        assert r["sources"] and r["message_id"]
        assert c.post("/chat", json={"question": "hello there", "mode": "Z"}).status_code == 400
        assert c.post("/feedback", json={"message_id": r["message_id"], "helpful": True}).json()["ok"]
        assert c.post("/feedback", json={"message_id": 999, "helpful": True}).status_code == 404
        saved = c.get(f"/history/{r['session_id']}").json()
        assert len(saved) == 1 and saved[0]["answer_origin"] == r["answer_origin"]
        s = c.post("/chat/stream", json={"question": "minimum attendance for final exam", "mode": "D"})
        assert "event: sources" in s.text and "event: done" in s.text


def test_sample_qa_chunk_ids_exist(chunks):
    ids = {c["id"] for c in chunks}
    for l in open(ROOT / "data" / "sample" / "sample_qa.jsonl", encoding="utf-8"):
        for cid in json.loads(l)["chunk_ids"]:
            assert cid in ids, cid
