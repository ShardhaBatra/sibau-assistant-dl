import sqlite3

from sibau import config


def test_legacy_history_survives_idempotent_metadata_migration(tmp_path, monkeypatch):
    from backend import main
    path = tmp_path / "old.db"
    monkeypatch.setattr(config, "DB_PATH", path)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,mode TEXT,question TEXT,answer TEXT,sources TEXT,refused INTEGER,latency_s REAL,created TEXT)")
        connection.execute("INSERT INTO messages VALUES(1,'old','D','Question','Existing answer','[]',0,0.1,'previous')")
    main.init_db()
    main.init_db()
    saved = main.history("old")
    assert len(saved) == 1 and saved[0]["answer"] == "Existing answer"
    assert saved[0]["answer_origin"] is None and saved[0]["verification_warnings"] == []
