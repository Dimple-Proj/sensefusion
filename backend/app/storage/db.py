"""SQLite persistence for events, faults, recoveries and battlefield experiments."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from app.core.config import DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, tick INTEGER,
    kind TEXT, modality TEXT, message TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS faults (id TEXT PRIMARY KEY, ts REAL, tick INTEGER, modality TEXT, type TEXT,
    severity REAL, ramp_s REAL, duration_s REAL, status TEXT, removed_tick INTEGER);
CREATE TABLE IF NOT EXISTS recoveries (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, modality TEXT,
    data TEXT);
CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, name TEXT,
    config TEXT, summary TEXT);
"""


class Store:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def _exec(self, sql, args=()):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def _query(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # events
    def add_event(self, tick, kind, modality, message, data=None):
        self._exec("INSERT INTO events (ts,tick,kind,modality,message,data) VALUES (?,?,?,?,?,?)",
                   (time.time(), tick, kind, modality, message, json.dumps(data or {})))

    def events(self, limit=100):
        rows = self._query("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["data"] = json.loads(r["data"] or "{}")
        return rows

    # faults
    def add_fault(self, f: dict, tick: int):
        self._exec("INSERT OR REPLACE INTO faults VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (f["id"], time.time(), tick, f["modality"], f["type"], f["severity"], f.get("ramp_s", 0),
                    f.get("duration_s"), "active", None))

    def end_fault(self, fid: str, tick: int):
        self._exec("UPDATE faults SET status='removed', removed_tick=? WHERE id=?", (tick, fid))

    def faults(self, limit=200):
        return self._query("SELECT * FROM faults ORDER BY ts DESC LIMIT ?", (limit,))

    # recoveries
    def add_recovery(self, rec: dict):
        self._exec("INSERT INTO recoveries (ts,modality,data) VALUES (?,?,?)",
                   (time.time(), rec["modality"], json.dumps(rec)))

    def recoveries(self, limit=100):
        rows = self._query("SELECT * FROM recoveries ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(json.loads(r["data"]), id=r["id"], ts=r["ts"]) for r in rows]

    # experiments
    def add_experiment(self, name, config, summary):
        cur = self._exec("INSERT INTO experiments (ts,name,config,summary) VALUES (?,?,?,?)",
                         (time.time(), name, json.dumps(config), json.dumps(summary)))
        return cur.lastrowid

    def experiments(self, limit=100):
        rows = self._query("SELECT * FROM experiments ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["config"] = json.loads(r["config"])
            r["summary"] = json.loads(r["summary"])
        return rows
