"""Controlled repair of stored turns after a redaction-rule fix.

Turns are append-only by design (a trigger refuses UPDATE). When a redaction rule is fixed, turns that were
redacted under the old rule are re-derived from their ORIGINAL source, re-redacted with the new rules, and
replaced only if the result differs. Done in one transaction: drop the guard trigger, update text + sha +
FTS row, restore the trigger, log a `runs` row. Dry-run by default.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from . import db, sources
from .redact import redact

GUARD = ("CREATE TRIGGER IF NOT EXISTS turns_no_update BEFORE UPDATE ON turns "
         "BEGIN SELECT RAISE(ABORT, 'turns are append-only'); END;")


def _jsonl_line(path: str, n: int) -> dict | None:
    with open(path, "rb") as fh:
        for i, raw in enumerate(fh, 1):
            if i == n:
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return None
    return None


def original(conn: sqlite3.Connection, row) -> str | None:
    """The turn's text re-derived from its source and cleaned exactly like ingest (before redaction)."""
    eid, seq, role, ext = row["episode_id"], int(row["seq"]), row["role"], row["ext_id"]
    meta = json.loads(conn.execute("SELECT meta FROM episodes WHERE id = ?", (eid,)).fetchone()[0] or "{}")
    clean = sources.clean_user if role == "user" else sources.clean_assistant
    kind = eid.split(":", 1)[0]
    if kind == "hermes" and ext:
        _, prof, mid = ext.split(":")
        path = dict(sources.HERMES_DBS).get(prof)
        if not path:
            return None
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        r = src.execute("SELECT content FROM messages WHERE id = ?", (int(mid),)).fetchone()
        src.close()
        return clean(r[0] or "") if r else None
    if kind == "claude":
        d = _jsonl_line(meta.get("file", ""), seq)
        return clean(sources._blocks_text((d or {}).get("message", {}).get("content"))) if d else None
    if kind == "grok":
        d = _jsonl_line(str(Path(meta.get("dir", "")) / "chat_history.jsonl"), seq)
        return clean(sources._blocks_text(d.get("content"))) if d else None
    if kind == "codex":
        d = _jsonl_line(meta.get("file", ""), seq)
        return clean((d or {}).get("payload", {}).get("message") or "") if d else None
    if kind == "export":
        text = Path(meta.get("file", "")).read_text(errors="replace")
        heads = list(sources._EXPORT_SESSION.finditer(text))
        i, k = (seq // 10_000) % 1_000, seq % 10_000
        if i >= len(heads):
            return None
        body = text[heads[i].end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        parts = sources._EXPORT_TURN.split(body)
        j = 1 + 2 * k
        if j + 1 >= len(parts):
            return None
        return clean(parts[j + 1].strip())
    return None


def plan(conn: sqlite3.Connection) -> list[dict]:
    out = []
    for r in conn.execute("SELECT id, episode_id, seq, role, text, ext_id FROM turns WHERE text LIKE '%[REDACTED:%'"):
        orig = original(conn, r)
        if orig is None:
            out.append({"id": r["id"], "episode": r["episode_id"], "status": "source-missing"})
            continue
        new, _ = redact(orig)
        if new != r["text"]:
            out.append({"id": r["id"], "episode": r["episode_id"], "status": "change", "old": r["text"], "new": new})
        else:
            out.append({"id": r["id"], "episode": r["episode_id"], "status": "same"})
    return out


def apply(conn: sqlite3.Connection, changes: list[dict]) -> int:
    todo = [c for c in changes if c["status"] == "change"]
    if not todo:
        return 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP TRIGGER IF EXISTS turns_no_update")
        for c in todo:
            conn.execute("INSERT INTO turns_fts(turns_fts, rowid, text) VALUES ('delete', ?, ?)", (c["id"], c["old"]))
            conn.execute("UPDATE turns SET text = ?, sha = ? WHERE id = ?", (c["new"], sources.sha(c["new"]), c["id"]))
            conn.execute("INSERT INTO turns_fts(rowid, text) VALUES (?, ?)", (c["id"], c["new"]))
        conn.execute(GUARD)
        conn.execute("INSERT INTO runs(kind, started_at, ended_at, status, stats) VALUES ('repair', ?, ?, 'ok', ?)",
                     (db.now_utc(), db.now_utc(), json.dumps({"what": "re-redacted turns after rule fix",
                                                               "turn_ids": [c["id"] for c in todo]})))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return len(todo)


def diff_snippet(old: str, new: str, width: int = 70) -> str:
    """Where the texts first differ, for a human check."""
    i = next((k for k, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    return f"old …{old[max(0, i - 30):i + width]!r}\n      new …{new[max(0, i - 30):i + width]!r}"
