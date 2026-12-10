"""Shared storage: SQLite database, demo locations, helpers. Thresholds elsewhere are DEMO assumptions."""
import sqlite3, time, os, threading
DB = os.environ.get("PHAROS_DB", "pharos.db")
# Sample coordinates for the demo only (approximate)
LOCATIONS = {
    "Warraq Ring Road Bridge": (30.1015, 31.2108),
    "Rod El Farag Axis Bridge": (30.0897, 31.2358),
    "6th October Bridge": (30.0565, 31.2310),
    "Maadi Ring Road Ramp": (29.9786, 31.2825),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, location TEXT, type TEXT,
  hazmat INT DEFAULT 0, stopped_sec REAL DEFAULT 0, smoke INT DEFAULT 0, density REAL DEFAULT 0,
  image TEXT, processed INT DEFAULT 0, source TEXT DEFAULT 'sim', raw TEXT);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY, event_id INT, ts REAL, severity INT,
  recipients TEXT, message TEXT, reasons TEXT, status TEXT, responded_ts REAL, escalated INT DEFAULT 0,
  count INT DEFAULT 1, last_ts REAL);
CREATE TABLE IF NOT EXISTS feed(id INTEGER PRIMARY KEY, ts REAL, source TEXT, raw TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS sources(name TEXT PRIMARY KEY, kind TEXT, last_seen REAL, interval REAL, status TEXT DEFAULT 'ok');
"""
_init, _lock = set(), threading.Lock()

def conn():
    c = sqlite3.connect(DB, timeout=10); c.row_factory = sqlite3.Row
    with _lock:
        if DB not in _init:
            c.execute("PRAGMA journal_mode=WAL"); c.executescript(SCHEMA); c.commit(); _init.add(DB)
    return c

def add_event(c, location, type, hazmat=0, stopped_sec=0, smoke=0, density=0, image=None, source="sim", raw=None, ts=None):
    c.execute("INSERT INTO events(ts,location,type,hazmat,stopped_sec,smoke,density,image,source,raw) VALUES(?,?,?,?,?,?,?,?,?,?)",
              (ts or time.time(), location, type, int(bool(hazmat)), stopped_sec, int(bool(smoke)), density, image, source, raw))
    c.commit()

def touch_source(c, name, kind, interval=None, now=None):
    """Record that a source is alive. `interval` = expected seconds between messages (None = never judged silent)."""
    c.execute("INSERT INTO sources(name,kind,last_seen,interval,status) VALUES(?,?,?,?,'ok') ON CONFLICT(name) DO UPDATE SET "
              "last_seen=excluded.last_seen, interval=COALESCE(excluded.interval, interval), status='ok'",
              (name, kind, now or time.time(), interval))
    c.commit()
