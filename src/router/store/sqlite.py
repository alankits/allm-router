"""The decision log: one row per request (PLAN section 5, store/).

Privacy default: store hashes, features and outcomes — never prompt text.
`log_content` stays false in every shipped default.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class DecisionStore:
    def __init__(self, db_path: str | Path = "router.db") -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.Lock()
        self.conn.executescript(_SCHEMA_PATH.read_text())
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)
            """
        )
        if self.conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
            self.conn.execute("INSERT INTO schema_version (version) VALUES (1)")
        self.conn.commit()

    # -- writing ------------------------------------------------------------
    def start_decision(self, decision: Any, session_id: str | None, api_format: str) -> int:
        with self.lock:
            cursor = self.conn.execute(
                """
                INSERT INTO decisions
                    (timestamp, session_id, step_index, api_format, chosen_model, tier,
                     source, reason, confidence, features_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _now_iso(),
                    session_id,
                    None,  # step_index arrives with Phase 2 features
                    api_format,
                    decision.model,
                    decision.tier,
                    decision.source,
                    decision.reason,
                    decision.confidence,
                    json.dumps(decision.features or {}),
                ),
            )
            self.conn.commit()
            return int(cursor.lastrowid)

    def finish_decision(
        self,
        decision_id: int,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        estimated_cost: float,
        latency_ms: float,
        error: str | None = None,
    ) -> None:
        with self.lock:
            self.conn.execute(
                """
                UPDATE decisions
                SET prompt_tokens = ?, completion_tokens = ?, estimated_cost = ?,
                    latency_ms = ?, error = ?
                WHERE id = ?
                """,
                (prompt_tokens, completion_tokens, estimated_cost, latency_ms, error, decision_id),
            )
            self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])

    # -- reading ------------------------------------------------------------
    def last(self, n: int = 20, session_id: str | None = None) -> Iterator[sqlite3.Row]:
        if session_id:
            rows = self.conn.execute(
                "SELECT * FROM decisions WHERE session_id = ? ORDER BY id DESC LIMIT ?", (session_id, n)
            )
        else:
            rows = self.conn.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (n,))
        yield from rows

    def get(self, decision_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()

    def close(self) -> None:
        self.conn.close()
