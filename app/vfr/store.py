"""SQLite storage. Forecasts and METARs are kept as they arrived; every judgement is worked out from them."""
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

# VFR_DATA: another folder for the database, such as a container's volume.
DATABASE = Path(os.environ.get("VFR_DATA") or Path(__file__).resolve().parent.parent) / "weather.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
  id INTEGER PRIMARY KEY, airport TEXT NOT NULL, source TEXT NOT NULL,   -- 'Norway' or 'TAF'
  issued TEXT NOT NULL, taken INTEGER NOT NULL, data TEXT NOT NULL, UNIQUE(airport, source, issued));
CREATE INDEX IF NOT EXISTS forecast_times ON forecasts(airport, taken);
CREATE TABLE IF NOT EXISTS metars (
  airport TEXT, obs_time INTEGER, data TEXT NOT NULL, PRIMARY KEY(airport, obs_time));
CREATE TABLE IF NOT EXISTS downloads (
  url TEXT PRIMARY KEY, expires REAL NOT NULL, last_modified TEXT, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        with self.db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, sql, *args):
        with self.db() as db:
            return [dict(r) for r in db.execute(sql, args)]

    def run(self, sql, *args):
        with self.db() as db:
            db.execute(sql, args)

    def add_forecast(self, airport, source, issued, taken, data):
        """Save a forecast once; the same issue seen again is ignored."""
        self.run("INSERT OR IGNORE INTO forecasts(airport,source,issued,taken,data) VALUES (?,?,?,?,?)",
                 airport, source, issued, int(taken), json.dumps(data, separators=(",", ":")))

    def forecasts(self, airport, since=0):
        found = self.rows("SELECT source,issued,taken,data FROM forecasts WHERE airport=? AND taken>=? ORDER BY taken,id",
                          airport, int(since))
        return [{**r, "data": json.loads(r["data"])} for r in found]

    def add_metars(self, metars):
        with self.db() as db:
            db.executemany("INSERT OR REPLACE INTO metars VALUES (?,?,?)",
                           [(m["icaoId"], m["obsTime"], json.dumps(m, separators=(",", ":"))) for m in metars])

    def metars(self, airport, since=0):
        return [json.loads(r["data"]) for r in self.rows(
            "SELECT data FROM metars WHERE airport=? AND obs_time>=? ORDER BY obs_time", airport, int(since))]

    def set_meta(self, key, value):
        self.run("INSERT OR REPLACE INTO meta VALUES (?,?)", key, json.dumps(value))

    def get_meta(self, key, default=None):
        found = self.rows("SELECT value FROM meta WHERE key=?", key)
        return json.loads(found[0]["value"]) if found else default
