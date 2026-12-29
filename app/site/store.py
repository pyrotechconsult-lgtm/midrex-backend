"""Append-only SQLite store. Rows are inserted, never updated or deleted."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone

LAYERS = ("raw", "validated", "reconciled", "estimated", "predicted", "decision")


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY AUTOINCREMENT, layer TEXT NOT NULL, created_utc TEXT NOT NULL, "
                            "snapshot TEXT NOT NULL, model TEXT, actor TEXT, body TEXT NOT NULL)")
            for op in ("UPDATE", "DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS no_{op.lower()} BEFORE {op} ON log BEGIN SELECT RAISE(ABORT, 'the log is append-only'); END")

    def add(self, layer: str, body: dict, model: str | None = None, actor: str | None = None) -> dict:
        if layer not in LAYERS:
            raise ValueError("unknown layer")
        text = json.dumps(body, sort_keys=True, allow_nan=False)
        snap = hashlib.sha256(text.encode()).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat()
        with self.lock, self.db:
            cur = self.db.execute("INSERT INTO log (layer, created_utc, snapshot, model, actor, body) VALUES (?,?,?,?,?,?)", (layer, now, snap, model, actor, text))
        return {"id": cur.lastrowid, "snapshot": snap, "created_utc": now}

    def list(self, layer: str, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT id, created_utc, snapshot, model, actor, body FROM log WHERE layer=? ORDER BY id DESC LIMIT ?", (layer, limit)).fetchall()
        return [{"id": r[0], "created_utc": r[1], "snapshot": r[2], "model": r[3], "actor": r[4], "body": json.loads(r[5])} for r in rows]
