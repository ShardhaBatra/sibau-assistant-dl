"""UI contract tests with a fake HTTP service, never real model inference."""
from pathlib import Path
from types import SimpleNamespace

import requests
from streamlit.testing.v1 import AppTest


def test_origin_and_feedback_survive_chat_reruns(monkeypatch):
    posts = []

    def response(value):
        return SimpleNamespace(json=lambda: value, raise_for_status=lambda: None)

    def get(url, **kwargs):
        return response({"status": "ok", "llm_backend": "mock", "embed_backend": "tfidf", "index_ready": True}
                        if url.endswith("health") else {"A": "Base", "B": "RAG", "C": "LoRA", "D": "LoRA RAG"})

    def post(url, **kwargs):
        posts.append((url, kwargs["json"]))
        if url.endswith("feedback"):
            return response({"ok": True})
        return response({"answer": "The listed fee is Rs. 135 [1].", "answer_origin": "source_fields",
                         "evidence_status": "source_fields", "sources": [], "verification_warnings": [],
                         "refused": False, "latency_s": 0.01, "mode": "D", "message_id": 23})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "frontend/app.py")).run()
    assert not app.exception
    app.chat_input[0].set_value("What is the fee?").run()
    assert not app.exception
    assert any("transcribed" in item.value for item in app.caption)
    app.button(key="up23").click().run()
    assert not app.exception
    assert posts[-1][1] == {"message_id": 23, "helpful": True}
    assert sum(url.endswith("chat") for url, _ in posts) == 1
    assert any("Feedback saved" in item.value for item in app.caption)
