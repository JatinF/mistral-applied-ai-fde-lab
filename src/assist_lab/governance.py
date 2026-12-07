"""Approvals. The agent cannot authorize its own write."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from assist_lab.errors import LabError

ACTORS = {
    "lab-analyst": {"token": "lab-analyst", "role": "analyst", "subject_id": "SYN-USER-ROWAN", "name": "Rowan Pike"},
    "lab-approver": {"token": "lab-approver", "role": "approver", "subject_id": "SYN-USER-SAMIRA", "name": "Samira Bell"},
}


def require_actor(token: str) -> dict:
    actor = ACTORS.get(token)
    if actor is None:
        raise LabError("permission_denied", "unknown lab actor")
    return actor


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                actor_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                approved_by TEXT
            );
            CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def draft(self, actor: dict, reason: str) -> dict:
        key = hashlib.sha256(f"{actor['subject_id']}|{reason}".encode()).hexdigest()
        with self._lock:
            existing = self._conn.execute("SELECT * FROM cases WHERE idempotency_key = ?", (key,)).fetchone()
            if existing is not None:
                return dict(existing)
            case_id = self._next()
            now = datetime.now(UTC).replace(microsecond=0).isoformat()
            self._conn.execute(
                "INSERT INTO cases VALUES (?, ?, ?, ?, 'pending_approval', ?, NULL)",
                (case_id, actor["subject_id"], reason, key, now),
            )
            self._conn.commit()
            return dict(self._conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone())

    def approve_open(self, actor: dict, case_id: str) -> dict:
        if actor["role"] != "approver":
            raise LabError("permission_denied", "a human approver is required")
        with self._lock:
            row = self._conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
            if row is None:
                raise LabError("not_found", "case was not found")
            if row["status"] in {"approved", "open"}:
                return dict(row)
            if row["status"] != "pending_approval":
                raise LabError("invalid", "case cannot be approved")
            self._conn.execute(
                "UPDATE cases SET status = 'open', approved_by = ? WHERE id = ?",
                (actor["subject_id"], case_id),
            )
            self._conn.commit()
            return dict(self._conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone())

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) AS n FROM cases").fetchone()["n"])

    def _next(self) -> str:
        row = self._conn.execute("SELECT value FROM counters WHERE name = 'case'").fetchone()
        value = 1 if row is None else int(row["value"]) + 1
        self._conn.execute(
            "INSERT INTO counters VALUES ('case', ?) ON CONFLICT(name) DO UPDATE SET value = excluded.value",
            (value,),
        )
        return f"CASE-{value:04d}"
