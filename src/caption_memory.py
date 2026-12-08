"""Searchable, room-scoped memory of Gemma's sampled video captions."""

import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal


class CaptionMemory:
    def __init__(self) -> None:
        self.path = Path(
            os.environ.get("VISION_MEMORY_DB") or "data/vision-memory.sqlite3"
        )

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS captions USING fts5(
                    caption, room UNINDEXED, observed_at UNINDEXED, track UNINDEXED,
                    frame UNINDEXED, model UNINDEXED, prompt UNINDEXED,
                    tokenize='porter unicode61'
                )"""
            )
            yield db

    def clear_room(self, room: str) -> None:
        if self.path.exists():
            with self.connect() as db:
                db.execute("DELETE FROM captions WHERE room = ?", (room,))

    def record(
        self,
        *,
        room: str,
        observed_at: str,
        track: str,
        frame: int,
        model: str,
        prompt: str,
        caption: str,
    ) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO captions (room, observed_at, track, frame, model, prompt, caption)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (room, observed_at, track, frame, model, prompt, caption),
            )

    def search(
        self, room: str, terms: list[str], order: Literal["earliest", "latest"]
    ) -> dict:
        # Keep FTS operators inside literal phrases, including any quoted input.
        phrases = [
            '"' + term.replace('"', '""') + '"' for term in terms if term.strip()
        ]
        if not 1 <= len(phrases) <= 8 or any(len(p) > 128 for p in phrases):
            return {"error": "Use one to eight short visual keywords or phrases."}
        ordering = "first_seen ASC" if order == "earliest" else "last_seen DESC"
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                f"""SELECT caption, prompt, MIN(observed_at) AS first_seen,
                           MAX(observed_at) AS last_seen
                    FROM captions WHERE room = ? AND caption MATCH ?
                    GROUP BY caption, prompt ORDER BY {ordering}, caption, prompt LIMIT 9""",
                (room, " OR ".join(phrases)),
            ).fetchall()
        return {
            "timezone": "UTC",
            "matches": [dict(row) for row in rows[:8]],
            "more_matches": len(rows) > 8,
        }
