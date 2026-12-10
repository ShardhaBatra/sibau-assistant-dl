"""Streamlit chat UI. Run: streamlit run frontend/app.py (backend must be running)."""
import os
import uuid

import requests
import streamlit as st

API = os.getenv("SIBAU_API", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="SIBAU Assistant", page_icon="🎓", layout="wide")

if "sid" not in st.session_state:
    st.session_state.sid = str(uuid.uuid4())
    st.session_state.msgs = []

try:
    health = requests.get(f"{API}/health", timeout=5).json()
    MODES = requests.get(f"{API}/modes", timeout=5).json()
except Exception:
    st.error(
        f"Cannot reach the SIBAU backend at {API}. "
        "Start it with: uvicorn backend.main:app --reload --port 8000"
    )
    st.stop()

with st.sidebar:
    st.title("🎓 SIBAU Assistant")
    st.caption(f"Backend: {health.get('llm_backend', 'unknown')} | "
               f"Embeddings: {health.get('embed_backend', 'unknown')}")
    if not health.get("index_ready", False):
        st.warning("The retrieval index is incomplete. Check index/meta.json, chunks.jsonl and embeddings.npy.")
    if health.get("llm_backend") == "mock":
        st.warning("Demo backend: this session does not measure the trained language model.")

    mode = st.selectbox(
        "Mode",
        list(MODES),
        index=3,
        format_func=lambda key: f"{key} – {MODES[key]}",
    )
    compare = st.checkbox("Compare all four modes")
    st.caption("A/C use the base/fine-tuned model without RAG. B/D add university-document retrieval.")

    if st.button("New chat"):
        st.session_state.sid = str(uuid.uuid4())
        st.session_state.msgs = []
        st.rerun()

    st.info(
        "Ask questions in English. Answers are grounded in the indexed university documents "
        "when retrieval is enabled. Verify important decisions with the relevant official office."
    )


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            page = source.get("page")
            page_text = f" | page {page}" if page not in (None, "") else ""
            rerank = source.get("rerank_score")
            rerank_text = f" | BGE {rerank}" if rerank is not None else ""
            st.markdown(
                f"**{source.get('doc', 'Document')} > {source.get('section', 'Section')}**"
                f"{page_text} | dense {source.get('score', 'n/a')}{rerank_text}"
            )
            st.caption(source.get("snippet", ""))
            st.caption(f"Chunk ID: {source.get('id', 'unknown')}")


def show_verification(result):
    origin = result.get("answer_origin")
    labels = {
        "source_fields": "Figures transcribed from explicit source fields.",
        "source_excerpt": "Source excerpts: review the quoted conditions; this may not be a complete answer.",
        "citation_recovered": "Citations recovered from literal source matches; completeness still needs checking.",
        "model": "Model answer: check the cited sources before relying on important details.",
    }
    if origin in labels:
        st.caption(labels[origin])
    status = result.get("evidence_status")
    if status and status not in {"not_applicable", "retrieved_context", "source_fields"}:
        st.warning(f"Evidence status: {status}")

    warnings = result.get("verification_warnings", []) or []
    if warnings:
        with st.expander("Evidence-check details"):
            if origin in {"source_excerpt", "source_fields"}:
                st.caption("These checks describe the model draft that was replaced by source text.")
            for warning in warnings:
                st.write(warning)

    if result.get("numeric_check_passed") is False and not result.get("verification_warnings"):
        st.warning("Some numeric claims require manual source checking.")


def send_feedback(message_id, helpful):
    try:
        response = requests.post(f"{API}/feedback", json={"message_id": message_id, "helpful": helpful}, timeout=10)
        response.raise_for_status()
        st.session_state.feedback_notice = f"Feedback saved for response {message_id}."
    except requests.RequestException:
        st.session_state.feedback_notice = "Feedback could not be saved. Please try again."


def show_feedback(message_id):
    if message_id is None:
        return
    up, down, _ = st.columns([1, 1, 8])
    up.button("👍", key=f"up{message_id}", on_click=send_feedback, args=(message_id, True))
    down.button("👎", key=f"dn{message_id}", on_click=send_feedback, args=(message_id, False))


def ask(question, selected_mode):
    response = requests.post(
        f"{API}/chat",
        json={
            "question": question,
            "mode": selected_mode,
            "session_id": st.session_state.sid,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


for message in st.session_state.msgs:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and not message.get("multi"):
            show_sources(message.get("sources", []))
            show_verification(message)
            show_feedback(message.get("message_id"))

if st.session_state.get("feedback_notice"):
    st.caption(st.session_state.feedback_notice)


question = st.chat_input("Ask a question in English about SIBAU attendance, exams, fees or policies...", key="question")
if question:
    st.session_state.msgs.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            if compare:
                columns = st.columns(4)
                for column, key in zip(columns, "ABCD"):
                    with column:
                        result = ask(question, key)
                        st.markdown(f"**{key}: {MODES[key]}**")
                        st.write(result["answer"])
                        st.caption(
                            f"{result['latency_s']}s"
                            + (" | refused" if result["refused"] else "")
                        )
                        show_verification(result)
                        show_sources(result.get("sources", []))

                st.session_state.msgs.append({
                    "role": "assistant",
                    "content": "(Compared all four modes above.)",
                    "multi": True,
                })
            else:
                with st.spinner("Searching university documents and generating an answer..."):
                    result = ask(question, mode)

                st.write(result["answer"])
                st.caption(
                    f"Mode {result['mode']} | {result['latency_s']}s"
                    + (" | refused" if result["refused"] else "")
                )
                show_verification(result)
                show_sources(result.get("sources", []))

                st.session_state.msgs.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                    "evidence_status": result.get("evidence_status"),
                    "numeric_check_passed": result.get("numeric_check_passed"),
                    "verification_warnings": result.get("verification_warnings", []),
                    "answer_origin": result.get("answer_origin"),
                    "message_id": result["message_id"],
                })
                show_feedback(result["message_id"])
        except requests.HTTPError as exc:
            detail = ""
            try:
                detail = exc.response.json().get("detail", "") if exc.response is not None else ""
            except Exception:
                pass
            st.error(f"Backend request failed: {detail or exc}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")
