"""Evaluation integrity checks without neural models or network calls."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("english_helpers", Path(__file__).parents[1] / "colab/english_eval_helpers.py")
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def test_context_uses_retrieved_order_and_never_injects_gold():
    questions = [{"id": "q1", "lang": "en", "question": "A question?", "answer": "SECRET GOLD", "chunk_ids": ["gold"]}]
    retrieval = [{"id": "q1", "question": "A question?", "retrieved_ids": ["b", "a"]}]
    chunks = [{"id": cid, "body": cid} for cid in ("a", "b", "gold")]
    contexts = helpers.make_contexts(questions, retrieval, chunks)
    assert [c["id"] for c in contexts["q1"]] == ["b", "a"]
    def build(question, context):
        return [{"role": "system", "content": "English"}, {"role": "user", "content": question + str(context)}]
    messages = helpers.make_messages(questions[0]["question"], contexts["q1"], build)
    assert "SECRET GOLD" not in str(messages)
    assert "gold" not in str(messages)


def test_non_english_duplicate_and_mismatched_retrieval_are_rejected():
    question = {"id": "q1", "lang": "roman_urdu", "question": "Question"}
    row = {"id": "q1", "question": "Question", "retrieved_ids": []}
    with pytest.raises(ValueError, match="English only"):
        helpers.make_contexts([question], [row], [])
    question["lang"] = "en"
    with pytest.raises(ValueError, match="exactly once"):
        helpers.make_contexts([question], [row, row], [])
    with pytest.raises(ValueError, match="mismatch"):
        helpers.make_contexts([question], [{**row, "question": "Other question"}], [])


def test_citation_labels_and_blind_pairs_are_diagnostic_and_reproducible():
    assert helpers.citation_check("Text [1] [0] [6]", 5)["invalid_labels"] == [0, 6]
    pairs = helpers.blind_pairs(["q1", "q2", "q3"])
    assert pairs == helpers.blind_pairs(["q1", "q2", "q3"])
    assert all(set(pair.values()) == {"base_rag", "lora_rag"} for pair in pairs.values())
