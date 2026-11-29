"""FastAPI backend.  Run: uvicorn backend.main:app --port 8000"""
import json
import sqlite3
import uuid
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from sibau import config, pipeline
from sibau.llm import get_llm
from sibau.prompts import is_refusal

@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(title="SIBAU Assistant", lifespan=lifespan)


@contextmanager
def db():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, mode TEXT, question TEXT,
            answer TEXT, sources TEXT, refused INTEGER, latency_s REAL,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
        c.execute("""CREATE TABLE IF NOT EXISTS feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER, helpful INTEGER, comment TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")




class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: str = "D"
    session_id: str | None = None


class FeedbackIn(BaseModel):
    message_id: int
    helpful: bool
    comment: str = ""


def _save(session_id, r, question):
    with db() as c:
        cur = c.execute("INSERT INTO messages(session_id,mode,question,answer,sources,refused,latency_s) VALUES(?,?,?,?,?,?,?)",
                        (session_id, r["mode"], question, r["answer"], json.dumps(r["sources"]),
                         int(r["refused"]), r["latency_s"]))
        return cur.lastrowid


def _check_mode(mode):
    mode = mode.upper()
    if mode not in pipeline.MODES:
        raise HTTPException(400, f"mode must be one of {list(pipeline.MODES)}")
    return mode


@app.get("/health")
def health():
    return {"status": "ok", "llm_backend": config.LLM_BACKEND, "embed_backend": config.EMBED_BACKEND}


@app.get("/modes")
def modes():
    return {k: v["label"] for k, v in pipeline.MODES.items()}


@app.post("/chat")
def chat(body: ChatIn):
    mode = _check_mode(body.mode)
    sid = body.session_id or str(uuid.uuid4())
    try:
        r = pipeline.answer(body.question, mode)
    except FileNotFoundError:
        raise HTTPException(503, "Index not built. Run: python -m sibau.ingest && python -m sibau.build_index")
    r.update(session_id=sid, message_id=_save(sid, r, body.question),
             disclaimer="Please verify important decisions with the official office.")
    return r


@app.post("/chat/stream")
def chat_stream(body: ChatIn):
    mode = _check_mode(body.mode)
    sid = body.session_id or str(uuid.uuid4())

    def gen():
        import time
        t0 = time.time()
        try:
            messages, chunks, shortcut = pipeline.prepare(body.question, mode)
        except FileNotFoundError:
            yield "event: error\ndata: index not built\n\n"
            return
        sources = [pipeline._source(c) for c in chunks]
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        parts = [shortcut] if shortcut is not None else []
        if shortcut is not None:
            yield f"event: token\ndata: {json.dumps(shortcut)}\n\n"
        else:
            for tok in get_llm(pipeline.MODES[mode]["model"]).stream(messages):
                parts.append(tok)
                yield f"event: token\ndata: {json.dumps(tok)}\n\n"
        text = "".join(parts).strip()
        r = {"answer": text, "mode": mode, "sources": sources, "refused": is_refusal(text),
             "latency_s": round(time.time() - t0, 3)}
        yield f"event: done\ndata: {json.dumps({'message_id': _save(sid, r, body.question), 'session_id': sid})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/feedback")
def feedback(body: FeedbackIn):
    with db() as c:
        if not c.execute("SELECT 1 FROM messages WHERE id=?", (body.message_id,)).fetchone():
            raise HTTPException(404, "unknown message_id")
        c.execute("INSERT INTO feedback(message_id,helpful,comment) VALUES(?,?,?)",
                  (body.message_id, int(body.helpful), body.comment))
    return {"ok": True}


@app.get("/history/{session_id}")
def history(session_id: str):
    with db() as c:
        rows = c.execute("SELECT id,mode,question,answer,sources,refused,created FROM messages WHERE session_id=? ORDER BY id",
                         (session_id,)).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]
