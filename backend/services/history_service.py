"""Stockage local SQLite de l'historique des analyses (F13-F16, RG9-RG10)."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backend.config import HISTORY_DB_PATH


class HistoryService:
    def __init__(self, db_path: Path = HISTORY_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    culture TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    level_or_confidence TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_entry(self, kind: str, culture: str, summary: str, level_or_confidence: str, payload: dict) -> tuple[int, str]:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO history (kind, culture, summary, level_or_confidence, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (kind, culture, summary, level_or_confidence, json.dumps(payload, ensure_ascii=False), created_at),
            )
            conn.commit()
            return int(cur.lastrowid), created_at

    def list_entries(self, culture: Optional[str] = None, kind: Optional[str] = None, limit: int = 50) -> list[dict]:
        query = "SELECT id, kind, culture, summary, level_or_confidence, payload_json, created_at FROM history WHERE 1=1"
        params = []
        if culture:
            query += " AND LOWER(culture) = LOWER(?)"
            params.append(culture.strip())
        if kind:
            query += " AND kind = ?"
            params.append(kind.strip())
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "culture": r["culture"],
                "summary": r["summary"],
                "level_or_confidence": r["level_or_confidence"],
                "payload": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_entry(self, item_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM history WHERE id = ?", (item_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM history")
            conn.commit()
            return int(cur.rowcount)
