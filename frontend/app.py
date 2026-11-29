"""Streamlit chat UI.  Run: streamlit run frontend/app.py   (backend must be running)"""
import os
import uuid

import requests
import streamlit as st

API = os.getenv("SIBAU_API", "http://localhost:8000")
st.set_page_config(page_title="SIBAU Assistant", page_icon="🎓", layout="wide")

if "sid" not in st.session_state:
    st.session_state.sid = str(uuid.uuid4())
    st.session_state.msgs = []

try:
    MODES = requests.get(f"{API}/modes", timeout=5).json()
except Exception:
    st.error(f"Cannot reach backend at {API}. Start it with: uvicorn backend.main:app --port 8000")
    st.stop()

with st.sidebar:
    st.title("🎓 SIBAU Assistant")
    mode = st.selectbox("Mode", list(MODES), index=3, format_func=lambda k: f"{k} - {MODES[k]}")
    compare = st.checkbox("Compare all four modes")
    st.caption("A/B use the base model; C/D use the fine-tuned model. B/D use retrieved documents.")
    if st.button("New chat"):
        st.session_state.sid = str(uuid.uuid4())
        st.session_state.msgs = []
        st.rerun()
    st.info("Answers come from university documents and may be incomplete. "
            "Please verify important decisions with the official office.")


def show_sources(sources):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{s['doc']} > {s['section']}** (page {s['page']}, score {s['score']})")
                st.caption(s["snippet"])


def ask(q, m):
    r = requests.post(f"{API}/chat", json={"question": q, "mode": m, "session_id": st.session_state.sid}, timeout=300)
    r.raise_for_status()
    return r.json()


for i, m in enumerate(st.session_state.msgs):
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m["role"] == "assistant" and not m.get("multi"):
            show_sources(m.get("sources"))

q = st.chat_input("Ask about attendance, exams, fees, grading...")
if q:
    st.session_state.msgs.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        try:
            if compare:
                cols = st.columns(4)
                for col, k in zip(cols, "ABCD"):
                    with col:
                        r = ask(q, k)
                        st.markdown(f"**{k}: {MODES[k]}**")
                        st.write(r["answer"])
                        st.caption(f"{r['latency_s']}s" + (" | refused" if r["refused"] else ""))
                        show_sources(r["sources"])
                st.session_state.msgs.append({"role": "assistant", "content": "(compared all four modes above)", "multi": True})
            else:
                with st.spinner("Thinking..."):
                    r = ask(q, mode)
                st.write(r["answer"])
                st.caption(f"Mode {r['mode']} | {r['latency_s']}s")
                show_sources(r["sources"])
                st.session_state.msgs.append({"role": "assistant", "content": r["answer"], "sources": r["sources"]})
                c1, c2, _ = st.columns([1, 1, 8])
                if c1.button("👍", key=f"up{r['message_id']}"):
                    requests.post(f"{API}/feedback", json={"message_id": r["message_id"], "helpful": True})
                if c2.button("👎", key=f"dn{r['message_id']}"):
                    requests.post(f"{API}/feedback", json={"message_id": r["message_id"], "helpful": False})
        except Exception as e:
            st.error(f"Request failed: {e}")
