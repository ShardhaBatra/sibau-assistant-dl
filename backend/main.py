"""FastAPI backend. Run: uvicorn backend.main:app --reload --port 8000."""
import json
import sqlite3
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from sibau import config, pipeline
from sibau.llm import get_llm
from sibau.prompts import is_refusal
from sibau.rag import numeric_claim_warnings


@asynccontextmanager
async def lifespan(_app):
    init_db()
    yield


app = FastAPI(title="SIBAU Assistant", version="2.1", lifespan=lifespan)


@contextmanager
def db():
    db_path = Path(config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db():
    with db() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            mode TEXT,
            question TEXT,
            answer TEXT,
            sources TEXT,
            refused INTEGER,
            latency_s REAL,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id INTEGER,
            helpful INTEGER,
            comment TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(messages)")}
        for name, kind in {"answer_origin": "TEXT", "evidence_status": "TEXT",
                           "verification_warnings": "TEXT", "numeric_check_passed": "INTEGER",
                           "model_called": "INTEGER"}.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE messages ADD COLUMN {name} {kind}")


class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    mode: str = "D"
    session_id: str | None = None


class FeedbackIn(BaseModel):
    message_id: int
    helpful: bool
    comment: str = ""


def _save(session_id, result, question):
    with db() as connection:
        cursor = connection.execute(
            "INSERT INTO messages(session_id,mode,question,answer,sources,refused,latency_s,"
            "answer_origin,evidence_status,verification_warnings,numeric_check_passed,model_called) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                session_id,
                result["mode"],
                question,
                result["answer"],
                json.dumps(result["sources"], ensure_ascii=False),
                int(result["refused"]),
                result["latency_s"],
                result.get("answer_origin"),
                result.get("evidence_status"),
                json.dumps(result.get("verification_warnings", [])),
                result.get("numeric_check_passed"),
                result.get("model_called"),
            ),
        )
        return cursor.lastrowid


def _check_mode(mode):
    normalized = mode.upper()
    if normalized not in pipeline.MODES:
        raise HTTPException(400, f"mode must be one of {list(pipeline.MODES)}")
    return normalized


@app.get("/health")
def health():
    index_dir = Path(config.INDEX_DIR)
    index_ready = all(
        (index_dir / name).is_file()
        for name in ("meta.json", "chunks.jsonl", "embeddings.npy")
    )
    return {
        "status": "ok",
        "version": "2.1",
        "llm_backend": config.LLM_BACKEND,
        "embed_backend": config.EMBED_BACKEND,
        "index_ready": index_ready,
    }


@app.get("/modes")
def modes():
    return {key: value["label"] for key, value in pipeline.MODES.items()}


@app.post("/chat")
def chat(body: ChatIn):
    mode = _check_mode(body.mode)
    session_id = body.session_id or str(uuid.uuid4())
    try:
        result = pipeline.answer(body.question.strip(), mode)
    except FileNotFoundError as exc:
        raise HTTPException(
            503,
            f"Required index or model file is missing: {exc}",
        ) from exc
    except ImportError as exc:
        raise HTTPException(503, f"Model dependency is unavailable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, f"Assistant request failed: {exc}") from exc

    result.update(
        session_id=session_id,
        message_id=_save(session_id, result, body.question),
        disclaimer="Please verify important decisions with the relevant official university office.",
    )
    return result


@app.post("/chat/stream")
def chat_stream(body: ChatIn):
    mode = _check_mode(body.mode)
    session_id = body.session_id or str(uuid.uuid4())

    def generate_events():
        import time

        started = time.perf_counter()
        try:
            messages, chunks, shortcut, evidence_status = pipeline.prepare_with_status(
                body.question.strip(), mode
            )
        except FileNotFoundError as exc:
            yield f"event: error\ndata: {json.dumps(str(exc))}\n\n"
            return
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps(str(exc))}\n\n"
            return

        sources = [pipeline._source(chunk) for chunk in chunks]
        yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"

        parts = []
        if shortcut is not None:
            parts.append(shortcut)
            yield f"event: token\ndata: {json.dumps(shortcut)}\n\n"
        else:
            try:
                llm = get_llm(pipeline.MODES[mode]["model"])
                for token in llm.stream(messages):
                    parts.append(token)
                    if not pipeline.MODES[mode]["rag"]:
                        yield f"event: token\ndata: {json.dumps(token)}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps(str(exc))}\n\n"
                return

        answer_text = "".join(parts).strip()
        grounded_warnings = []
        answer_origin = "source_fields" if evidence_status == "source_fields" else "guard" if shortcut else "model"
        if shortcut is None and pipeline.MODES[mode]["rag"]:
            grounded = pipeline.finalize_answer(body.question.strip(), chunks, answer_text)
            answer_text = grounded["answer"]
            grounded_warnings = grounded["verification_warnings"]
            answer_origin = grounded["answer_origin"]
            # Do not emit an unchecked response and then silently replace it.
            yield f"event: token\ndata: {json.dumps(answer_text)}\n\n"
        numeric_warnings = (
            numeric_claim_warnings(answer_text, body.question, chunks)
            if chunks and not is_refusal(answer_text) else []
        )
        warnings = list(dict.fromkeys(grounded_warnings + numeric_warnings))
        result = {
            "answer": answer_text,
            "answer_origin": answer_origin,
            "model_called": shortcut is None,
            "mode": mode,
            "sources": sources,
            "refused": is_refusal(answer_text),
            "latency_s": round(time.perf_counter() - started, 3),
            "evidence_status": evidence_status,
            "numeric_check_passed": not numeric_warnings if chunks and not is_refusal(answer_text) else None,
            "verification_warnings": warnings,
        }
        message_id = _save(session_id, result, body.question)
        yield (
            "event: done\ndata: "
            + json.dumps(
                {
                    "message_id": message_id,
                    "session_id": session_id,
                    "evidence_status": evidence_status,
                    "verification_warnings": warnings,
                    "answer_origin": answer_origin,
                },
                ensure_ascii=False,
            )
            + "\n\n"
        )

    return StreamingResponse(generate_events(), media_type="text/event-stream")


@app.post("/feedback")
def feedback(body: FeedbackIn):
    with db() as connection:
        exists = connection.execute(
            "SELECT 1 FROM messages WHERE id=?",
            (body.message_id,),
        ).fetchone()
        if not exists:
            raise HTTPException(404, "unknown message_id")
        connection.execute(
            "INSERT INTO feedback(message_id,helpful,comment) VALUES(?,?,?)",
            (body.message_id, int(body.helpful), body.comment),
        )
    return {"ok": True}


@app.get("/history/{session_id}")
def history(session_id: str):
    with db() as connection:
        rows = connection.execute(
            "SELECT id,mode,question,answer,sources,refused,created,answer_origin,evidence_status,"
            "verification_warnings,numeric_check_passed,model_called "
            "FROM messages WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [
        {**dict(row), "sources": json.loads(row["sources"]),
         "verification_warnings": json.loads(row["verification_warnings"] or "[]")}
        for row in rows
    ]
