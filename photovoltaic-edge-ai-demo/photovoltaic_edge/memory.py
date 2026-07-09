from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import Lock
from typing import Any


class MemoryStore:
    def __init__(self, path: str = "runtime/memory.db") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    fault_type TEXT,
                    level TEXT,
                    success INTEGER DEFAULT 1
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT
                )
                """
            )
            self._conn.commit()

    def add_observation(self, ts: float, kind: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO observations(ts, kind, payload) VALUES (?, ?, ?)",
                (ts, kind, json.dumps(payload, ensure_ascii=False)),
            )
            self._conn.commit()

    def add_cycle(
        self,
        ts: float,
        sample: dict[str, Any],
        diagnosis: dict[str, Any],
        control: dict[str, Any],
    ) -> None:
        rows = (
            (ts, "sample", json.dumps(sample, ensure_ascii=False, separators=(",", ":"))),
            (ts, "diagnosis", json.dumps(diagnosis, ensure_ascii=False, separators=(",", ":"))),
            (ts, "control", json.dumps(control, ensure_ascii=False, separators=(",", ":"))),
        )
        with self._lock:
            self._conn.executemany(
                "INSERT INTO observations(ts, kind, payload) VALUES (?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def add_qa(self, ts: float, question: str, answer: str, fault_type: str = "", level: str = "", success: int = 1) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO qa_pairs(ts, question, answer, fault_type, level, success) VALUES (?, ?, ?, ?, ?, ?)",
                (ts, question, answer, fault_type, level, success),
            )
            self._conn.commit()

    def count_qa(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM qa_pairs").fetchone()
        return int(row[0]) if row else 0

    def add_rule(self, ts: float, title: str, content: str, tags: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO rules(ts, title, content, tags) VALUES (?, ?, ?, ?)",
                (ts, title, content, tags),
            )
            self._conn.commit()

    def recent_context(self, limit: int = 5) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, payload FROM observations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        items = []
        for kind, payload in rows:
            try:
                data = json.loads(payload)
            except Exception:
                data = payload
            items.append(_format_observation(kind, data))
        return list(reversed(items))

    def similar_qas(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query_l = query.lower()
        with self._lock:
            rows = self._conn.execute(
                "SELECT question, answer, fault_type, level FROM qa_pairs ORDER BY id DESC LIMIT 80"
            ).fetchall()
        scored = []
        for question, answer, fault_type, level in rows:
            score = _text_score(query_l, question.lower())
            if score > 0:
                scored.append({
                    "question": question,
                    "answer": answer,
                    "fault_type": fault_type,
                    "level": level,
                    "score": score,
                })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]

    def latest_rules(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT title, content, tags FROM rules ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"title": t, "content": c, "tags": tags or ""} for t, c, tags in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _text_score(query: str, text: str) -> int:
    tokens = [t for t in query.replace("？", " ").replace("，", " ").split() if len(t) >= 2]
    if not tokens:
        tokens = [query]
    score = 0
    for token in tokens:
        if token and token in text:
            score += len(token)
    return score


def _format_observation(kind: str, data: Any) -> str:
    if not isinstance(data, dict):
        return f"{kind}: {data}"
    if kind == "sample":
        return (
            f"sample pv={data.get('pv_power', '--')}W "
            f"soc={round(float(data.get('estimated_soc', 0.0)) * 100)}% "
            f"temp={data.get('temperature', '--')}C"
        )
    if kind == "diagnosis":
        return (
            f"diagnosis {data.get('level', '--')}/{data.get('fault_type', '--')} "
            f"score={data.get('abnormal_score', '--')}"
        )
    if kind == "control":
        return f"control mode={data.get('mode', '--')} action={data.get('last_action', '--')}"
    return f"{kind}: {data}"
