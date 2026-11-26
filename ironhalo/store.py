"""SQLite store: every event, distance sample, decision, alert, command, incident and approval.

One file (data/ironhalo.db) shared by the agent service, the machine simulator and the
dashboard. WAL mode lets several processes read and write it safely at the same time.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  id TEXT PRIMARY KEY, run_id TEXT, scenario TEXT, t REAL, frame INTEGER, level TEXT,
  previous TEXT, action TEXT, person_id INTEGER, machine_id INTEGER, distance_m REAL,
  ttc_s REAL, wall_ts REAL);
CREATE TABLE IF NOT EXISTS telemetry(
  run_id TEXT, t REAL, person_id INTEGER, machine_id INTEGER, distance_m REAL,
  closing_mps REAL, ttc_s REAL, predicted_min_m REAL, level TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, event_id TEXT, level TEXT, action TEXT,
  reasoning TEXT, tools TEXT, source TEXT, latency_ms REAL, wall_ts REAL);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, event_id TEXT, target TEXT,
  severity TEXT, message TEXT, wall_ts REAL);
CREATE TABLE IF NOT EXISTS commands(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, cmd TEXT, source TEXT, reason TEXT,
  latency_ms REAL, wall_ts REAL);
CREATE TABLE IF NOT EXISTS incidents(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, event_id TEXT, severity TEXT,
  summary TEXT, wall_ts REAL);
CREATE TABLE IF NOT EXISTS approvals(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, event_id TEXT, request TEXT,
  reason TEXT, status TEXT, wall_ts REAL, resolved_ts REAL);
CREATE INDEX IF NOT EXISTS ix_tel ON telemetry(run_id, t);
"""
TABLES = ("events", "telemetry", "decisions", "alerts", "commands", "incidents", "approvals")


class Store:
    def __init__(self, path: str | Path = "data/ironhalo.db"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self._cols = {t: [r["name"] for r in self.db.execute(f"PRAGMA table_info({t})")] for t in TABLES}

    def insert(self, table: str, **row) -> int:
        cols = self._cols[table]
        if "wall_ts" in cols:
            row.setdefault("wall_ts", time.time())
        data = {k: v for k, v in row.items() if k in cols}
        sql = f"INSERT OR REPLACE INTO {table}({','.join(data)}) VALUES({','.join('?' * len(data))})"
        with self._lock:
            cur = self.db.execute(sql, list(data.values()))
            self.db.commit()
            return cur.lastrowid

    def insert_many(self, table: str, rows: list[dict]):
        if not rows:
            return
        cols = [c for c in self._cols[table] if c in rows[0]]
        sql = f"INSERT INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})"
        with self._lock:
            self.db.executemany(sql, [[r.get(c) for c in cols] for r in rows])
            self.db.commit()

    def update(self, table: str, row_id: int, **fields):
        sets = ",".join(f"{k}=?" for k in fields)
        with self._lock:
            self.db.execute(f"UPDATE {table} SET {sets} WHERE id=?", [*fields.values(), row_id])
            self.db.commit()

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    def clear(self):
        with self._lock:
            for t in TABLES:
                self.db.execute(f"DELETE FROM {t}")
            self.db.commit()
