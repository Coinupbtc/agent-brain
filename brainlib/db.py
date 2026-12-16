"""SQLite store: episodes (append-only), facts (bi-temporal), evidence, events, vectors, links."""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from . import config

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);

-- Layer 1: episodes. Turns are append-only (triggers below); text is redacted before insert.
CREATE TABLE IF NOT EXISTS episodes(
  id TEXT PRIMARY KEY, source TEXT NOT NULL, title TEXT, started_at TEXT, last_at TEXT,
  n_turns INTEGER NOT NULL DEFAULT 0, meta TEXT);
CREATE TABLE IF NOT EXISTS turns(
  id INTEGER PRIMARY KEY, episode_id TEXT NOT NULL, seq INTEGER NOT NULL, ts TEXT NOT NULL,
  role TEXT NOT NULL, text TEXT NOT NULL, sha TEXT NOT NULL, ext_id TEXT,
  UNIQUE(episode_id, seq));
CREATE UNIQUE INDEX IF NOT EXISTS turns_ext ON turns(ext_id) WHERE ext_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS turns_ts ON turns(ts);
CREATE TRIGGER IF NOT EXISTS turns_no_update BEFORE UPDATE ON turns
  BEGIN SELECT RAISE(ABORT, 'turns are append-only'); END;
CREATE TRIGGER IF NOT EXISTS turns_no_delete BEFORE DELETE ON turns
  BEGIN SELECT RAISE(ABORT, 'turns are append-only'); END;
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
  text, content='turns', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns
  BEGIN INSERT INTO turns_fts(rowid, text) VALUES (new.id, new.text); END;

CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY, value TEXT, updated_at TEXT);

-- Consolidation queue: episode slices and notes waiting to become facts.
CREATE TABLE IF NOT EXISTS work(
  ref TEXT PRIMARY KEY, kind TEXT NOT NULL, source_ref TEXT NOT NULL, sha TEXT NOT NULL,
  tier INTEGER NOT NULL DEFAULT 5, status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0, src_date TEXT, queued_at TEXT, done_at TEXT,
  n_facts INTEGER, error TEXT, meta TEXT, claimed_at TEXT);
CREATE INDEX IF NOT EXISTS work_pending ON work(status, tier, src_date);
CREATE TABLE IF NOT EXISTS notes(path TEXT PRIMARY KEY, sha TEXT, kind TEXT, src_date TEXT, seen_at TEXT);
-- delta learning (2026-11-19): block hashes of the version of each note last LEARNED (see brainlib/delta.py)
CREATE TABLE IF NOT EXISTS note_blocks(path TEXT PRIMARY KEY, sha TEXT NOT NULL, hashes TEXT NOT NULL, learned_at TEXT NOT NULL);

-- Layer 2: facts. valid_* = world time (local dates); first/last_seen = evidence time (UTC);
-- recorded_at/updated_at = when the brain wrote it. Statements never change: corrections are new facts.
CREATE TABLE IF NOT EXISTS facts(
  rid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,
  topic TEXT NOT NULL, subject TEXT NOT NULL, statement TEXT NOT NULL, kind TEXT NOT NULL,
  why TEXT NOT NULL DEFAULT '',
  valid_from TEXT, valid_to TEXT, first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
  recorded_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  status TEXT NOT NULL, superseded_by TEXT, relation TEXT,
  confidence REAL NOT NULL, origin TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0,
  n_sources INTEGER NOT NULL DEFAULT 1, activation REAL, act_at TEXT);
CREATE INDEX IF NOT EXISTS facts_topic ON facts(topic, status);
CREATE INDEX IF NOT EXISTS facts_subject ON facts(subject);
CREATE TRIGGER IF NOT EXISTS facts_statement_frozen BEFORE UPDATE OF statement ON facts
  WHEN new.statement IS NOT old.statement
  BEGIN SELECT RAISE(ABORT, 'fact statements are immutable; write a correction'); END;
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  subject, statement, why, content='facts', content_rowid='rid', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, subject, statement, why) VALUES (new.rid, new.subject, new.statement, new.why);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, subject, statement, why)
    VALUES ('delete', old.rid, old.subject, old.statement, old.why);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF subject, why ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, subject, statement, why)
    VALUES ('delete', old.rid, old.subject, old.statement, old.why);
  INSERT INTO facts_fts(rowid, subject, statement, why) VALUES (new.rid, new.subject, new.statement, new.why);
END;

CREATE TABLE IF NOT EXISTS evidence(
  id INTEGER PRIMARY KEY, fact_id TEXT NOT NULL, source_ref TEXT NOT NULL, ts TEXT,
  quote TEXT NOT NULL DEFAULT '', role TEXT, added_at TEXT, UNIQUE(fact_id, source_ref, quote));
CREATE INDEX IF NOT EXISTS evidence_fact ON evidence(fact_id);
CREATE INDEX IF NOT EXISTS evidence_source ON evidence(source_ref);

CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, fact_id TEXT, ts TEXT NOT NULL, event TEXT NOT NULL, detail TEXT);
CREATE INDEX IF NOT EXISTS events_fact ON events(fact_id, event);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS vecs(rid INTEGER PRIMARY KEY, model TEXT NOT NULL, text_sha TEXT NOT NULL, vec BLOB NOT NULL);

CREATE TABLE IF NOT EXISTS links(
  id INTEGER PRIMARY KEY, a TEXT NOT NULL, b TEXT NOT NULL, relation TEXT, insight TEXT,
  so_what TEXT, created_at TEXT, origin TEXT,
  status TEXT NOT NULL DEFAULT 'open', verified_note TEXT DEFAULT '', updated_at TEXT DEFAULT '',
  UNIQUE(a, b));

CREATE TABLE IF NOT EXISTS pages(path TEXT PRIMARY KEY, block_sha TEXT, block TEXT, ids TEXT, written_at TEXT);
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, kind TEXT, started_at TEXT, ended_at TEXT, status TEXT, stats TEXT);
-- gist layer (2026-11-08): one dated paragraph per subject with many facts; rebuilt when the subject's facts change
CREATE TABLE IF NOT EXISTS digests(
  subject TEXT PRIMARY KEY, topic TEXT NOT NULL, text TEXT NOT NULL, n_facts INTEGER NOT NULL,
  fact_ids TEXT NOT NULL, sha TEXT NOT NULL, as_of TEXT NOT NULL, updated_at TEXT NOT NULL, model TEXT);

-- 2026-12-14 upgrades: canonical entity/alias registry, unified open loops, and recall telemetry
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, canonical TEXT NOT NULL, topic TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  UNIQUE(canonical, topic));
CREATE TABLE IF NOT EXISTS entity_aliases(
  alias_norm TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '',
  alias_raw TEXT NOT NULL,
  entity_id INTEGER NOT NULL REFERENCES entities(id),
  confidence REAL NOT NULL DEFAULT 1.0, source TEXT NOT NULL DEFAULT 'auto', created_at TEXT NOT NULL,
  PRIMARY KEY (alias_norm, topic));
CREATE INDEX IF NOT EXISTS entity_aliases_ent ON entity_aliases(entity_id);

CREATE TABLE IF NOT EXISTS open_loops(
  id TEXT PRIMARY KEY, fact_id TEXT, topic TEXT NOT NULL, title TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open', due_date TEXT, waiting_on TEXT NOT NULL DEFAULT '',
  priority INTEGER NOT NULL DEFAULT 2, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  closed_at TEXT, source_ref TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS open_loops_status ON open_loops(status, priority, due_date);

CREATE TABLE IF NOT EXISTS recall_log(
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, agent TEXT NOT NULL DEFAULT 'unknown',
  q_hash TEXT NOT NULL, q_preview TEXT NOT NULL, mode TEXT NOT NULL,
  n_hits INTEGER NOT NULL, top_score REAL NOT NULL, ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS recall_log_ts ON recall_log(ts, n_hits);
"""


def connect(readonly: bool = False, timeout_s: float = 30.0) -> sqlite3.Connection:
    config.DATA.mkdir(parents=True, exist_ok=True)
    os.chmod(config.DATA, 0o700)
    if readonly:
        conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True, timeout=timeout_s)
    else:
        new = not config.DB_PATH.exists()
        conn = sqlite3.connect(str(config.DB_PATH), timeout=timeout_s)
        if new:
            os.chmod(config.DB_PATH, 0o600)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout_s * 1000)}")
    return conn


def init(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(work)")}
    if "claimed_at" not in cols:  # migration for the first store (2026-11-02)
        conn.execute("ALTER TABLE work ADD COLUMN claimed_at TEXT")
    lcols = {r[1] for r in conn.execute("PRAGMA table_info(links)")}
    if "status" not in lcols:
        conn.execute("ALTER TABLE links ADD COLUMN status TEXT NOT NULL DEFAULT 'open'")
    if "verified_note" not in lcols:
        conn.execute("ALTER TABLE links ADD COLUMN verified_note TEXT DEFAULT ''")
    if "updated_at" not in lcols:
        conn.execute("ALTER TABLE links ADD COLUMN updated_at TEXT DEFAULT ''")
    acols = {r[1] for r in conn.execute("PRAGMA table_info(entity_aliases)")}
    if "topic" not in acols:
        conn.executescript("""
        CREATE TABLE entities_v2(
          id INTEGER PRIMARY KEY, canonical TEXT NOT NULL, topic TEXT NOT NULL,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          UNIQUE(canonical, topic));
        INSERT OR IGNORE INTO entities_v2(id, canonical, topic, created_at, updated_at)
          SELECT id, canonical, topic, created_at, updated_at FROM entities;
        CREATE TABLE entity_aliases_v2(
          alias_norm TEXT NOT NULL, topic TEXT NOT NULL DEFAULT '',
          alias_raw TEXT NOT NULL,
          entity_id INTEGER NOT NULL REFERENCES entities(id),
          confidence REAL NOT NULL DEFAULT 1.0, source TEXT NOT NULL DEFAULT 'auto', created_at TEXT NOT NULL,
          PRIMARY KEY (alias_norm, topic));
        INSERT OR IGNORE INTO entity_aliases_v2(alias_norm, topic, alias_raw, entity_id, confidence, source, created_at)
          SELECT a.alias_norm, COALESCE(e.topic, ''), a.alias_raw, a.entity_id, a.confidence, a.source, a.created_at
          FROM entity_aliases a LEFT JOIN entities e ON e.id = a.entity_id;
        DROP TABLE entity_aliases;
        DROP TABLE entities;
        ALTER TABLE entities_v2 RENAME TO entities;
        ALTER TABLE entity_aliases_v2 RENAME TO entity_aliases;
        CREATE INDEX IF NOT EXISTS entity_aliases_ent ON entity_aliases(entity_id);
        """)
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('generation', '0')")
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)", (now_utc(),))
    conn.commit()


def open_db(readonly: bool = False) -> sqlite3.Connection:
    conn = connect(readonly=readonly)
    if not readonly:
        init(conn)
    return conn


def bump_generation(conn: sqlite3.Connection) -> None:
    """Tell readers (the daemon) that facts changed."""
    conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = 'generation'")


def generation(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()
    return int(row[0]) if row else 0


def meta_get(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, value))


# ---- time helpers -------------------------------------------------------------------------
_TZ = ZoneInfo(config.TZ)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ts_from_epoch(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(ts: str) -> datetime:
    s = ts.strip().replace("Z", "+00:00")
    if len(s) == 10:
        return datetime.fromisoformat(s).replace(tzinfo=_TZ)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def norm_ts(ts: str) -> str:
    """Any ISO-ish timestamp -> UTC Z string."""
    return parse_ts(ts).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_date(ts: str) -> str:
    return parse_ts(ts).astimezone(_TZ).strftime("%Y-%m-%d")


def local_stamp(ts: str) -> str:
    return parse_ts(ts).astimezone(_TZ).strftime("%Y-%m-%d %H:%M %Z")


def today_local() -> str:
    return datetime.now(_TZ).strftime("%Y-%m-%d")


def age_days(ts: str, now: float | None = None) -> float:
    now = now if now is not None else time.time()
    return max(0.0, (now - parse_ts(ts).timestamp()) / 86400.0)
