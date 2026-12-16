"""Delta learning: a note that changed is learned from its CHANGED blocks, not from scratch.

Measured 2026-11-19 (nights 11-15..11-19): agents edit the big trackers every day (new-ai.md 295 KB, research/connections.md
241 KB, crypto-opportunities.md 181 KB, CURRENT.md 54 KB learned 25x in 10 days), and every edit re-learned the whole note:
82 vault-wiki items averaged 19 min each and 67 % of their facts came back "same" (Hermes MEMORY.md 87 %, Grok topics 84 %).
Every one of those "same" answers cost an extraction pass and a judge call with thinking.

Now the brain keeps a hash per block (paragraph, list item, table row, heading, code fence) of the version it last learned.
A new version is learned from the blocks it has not seen, each under its heading path (plus a table's header row), so a
one-line change to a 295 KB tracker costs one small chunk. A note learned for the first time, or rewritten for the most
part (> REWRITE_SHARE of its text new), is still learned in full. Frontmatter is context only: an `updated:` bump is not news.
Nothing about removed text changes: facts are never deleted because a line went away (history stays history).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass

from . import db

REWRITE_SHARE = 0.5          # more than this share of the text new -> learn the whole note
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LIST = re.compile(r"^(\s*)(?:[-*+]|\d{1,3}[.)])\s+")
_FENCE = re.compile(r"^\s*(```|~~~)")
_FRONT = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)


@dataclass
class Block:
    kind: str             # heading | item | row | code | para
    text: str
    path: tuple[str, ...]  # heading path above it
    table_head: str = ""   # for table rows: the table's header + separator rows


def _norm(s: str) -> str:
    return " ".join(s.split())


def block_hash(text: str) -> str:
    return hashlib.sha1(_norm(text).encode()).hexdigest()[:16]


def split_front(text: str) -> tuple[str, str]:
    m = _FRONT.match(text)
    return (m.group(0), text[m.end():]) if m else ("", text)


def blocks(text: str) -> list[Block]:
    """Split a markdown note (frontmatter removed) into blocks that change independently."""
    _, body = split_front(text)
    out: list[Block] = []
    path: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_kind = ""
    table: list[str] = []          # rows of the table being read (for header context)
    fence = False

    def heading_path() -> tuple[str, ...]:
        return tuple(h for _, h in path)

    def flush():
        nonlocal cur, cur_kind
        if cur and "".join(cur).strip():
            out.append(Block(cur_kind or "para", "\n".join(cur).rstrip(), heading_path()))
        cur, cur_kind = [], ""

    for line in body.splitlines():
        if fence:
            cur.append(line)
            if _FENCE.match(line):
                fence = False
                flush()
            continue
        if _FENCE.match(line):
            flush()
            table = []
            cur, cur_kind, fence = [line], "code", True
            continue
        if not line.strip():
            flush()
            table = []
            continue
        m = _HEADING.match(line)
        if m:
            flush()
            table = []
            level = len(m.group(1))
            path = [(lv, h) for lv, h in path if lv < level] + [(level, m.group(2).strip())]
            out.append(Block("heading", line.rstrip(), heading_path()[:-1]))
            continue
        if line.lstrip().startswith("|"):
            flush()
            table.append(line.rstrip())
            head = "\n".join(table[:2]) if len(table) > 2 else ""
            out.append(Block("row", line.rstrip(), heading_path(), table_head=head))
            continue
        table = []
        if _LIST.match(line):
            flush()
            cur, cur_kind = [line], "item"
            continue
        if cur_kind == "item" or cur_kind == "para":
            cur.append(line)        # continuation of an item or a paragraph
            continue
        cur, cur_kind = [line], "para"
    flush()
    return out


def hashes(text: str) -> list[str]:
    return sorted({block_hash(b.text) for b in blocks(text)})


# ---- store ----------------------------------------------------------------------------------
def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS note_blocks(path TEXT PRIMARY KEY, sha TEXT NOT NULL, "
                 "hashes TEXT NOT NULL, learned_at TEXT NOT NULL)")


def remember(conn: sqlite3.Connection, path: str, sha: str, text: str) -> None:
    """The version just learned becomes the baseline for the next one."""
    conn.execute("INSERT INTO note_blocks(path, sha, hashes, learned_at) VALUES (?,?,?,?) ON CONFLICT(path) DO UPDATE "
                 "SET sha=excluded.sha, hashes=excluded.hashes, learned_at=excluded.learned_at",
                 (path, sha, json.dumps(hashes(text)), db.now_utc()))


def has_baseline(conn: sqlite3.Connection, path: str) -> bool:
    return conn.execute("SELECT 1 FROM note_blocks WHERE path = ?", (path,)).fetchone() is not None


def seed_if_learned(conn: sqlite3.Connection, path: str, sha: str, text: str) -> bool:
    """A note whose current version was already learned in full (work item done for this exact sha) and has no
    baseline yet gets one now — so its NEXT change is learned as a delta. Never seeds an unlearned version."""
    if has_baseline(conn, path):
        return False
    done = conn.execute("SELECT 1 FROM work WHERE kind = 'note' AND source_ref = ? AND sha = ? AND status = 'done'",
                        (path, sha)).fetchone()
    if not done:
        return False
    remember(conn, path, sha, text)
    return True


# ---- the delta ------------------------------------------------------------------------------
@dataclass
class Delta:
    full: bool               # learn the whole note (no baseline, or mostly rewritten)
    text: str = ""           # the changed blocks under their headings ('' = nothing new)
    changed_chars: int = 0
    total_chars: int = 0
    changed_blocks: int = 0
    total_blocks: int = 0

    def stats(self) -> dict:
        return {"delta": not self.full, "changed_chars": self.changed_chars, "total_chars": self.total_chars,
                "changed_blocks": self.changed_blocks, "total_blocks": self.total_blocks}


def compute(conn: sqlite3.Connection, path: str, text: str) -> Delta:
    row = conn.execute("SELECT hashes FROM note_blocks WHERE path = ?", (path,)).fetchone()
    bl = blocks(text)
    total = sum(len(b.text) for b in bl if b.kind != "heading")
    if row is None:
        return Delta(full=True, total_chars=total, total_blocks=len(bl))
    old = set(json.loads(row[0]))
    changed = [b for b in bl if block_hash(b.text) not in old]
    content = [b for b in changed if b.kind != "heading"]   # a renamed heading alone is not news
    n_chars = sum(len(b.text) for b in content)
    d = Delta(full=False, changed_chars=n_chars, total_chars=total, changed_blocks=len(content), total_blocks=len(bl))
    if not content:
        return d
    if total and n_chars > REWRITE_SHARE * total:
        d.full = True
        return d
    d.text = render(content)
    return d


def render(changed: list[Block]) -> str:
    """Changed blocks grouped under their heading paths; table rows carry their header row."""
    parts: list[str] = []
    last_path: tuple[str, ...] | None = None
    last_head = ""
    for b in changed:
        if b.path != last_path:
            parts.append("")
            parts.append("§ " + (" > ".join(b.path) if b.path else "(top of note)"))
            last_path, last_head = b.path, ""
        if b.kind == "row" and b.table_head and b.table_head != last_head:
            parts.append(b.table_head)
            last_head = b.table_head
        parts.append(b.text)
    return "\n".join(parts).strip() + "\n"


def seed_from_git(conn: sqlite3.Connection, path: str, max_revs: int = 60) -> bool:
    """One-off (deploy, 2026-11-19): a vault note edited since it was last learned has no baseline from the scan.
    The vault is a git repo; find the revision whose exact text the brain learned (sha1 of the text = the work item's
    sha) and use THAT as the baseline. No exact match = no seed (the note is learned in full once, as before)."""
    import subprocess
    from pathlib import Path
    if has_baseline(conn, path):
        return False
    row = conn.execute("SELECT sha FROM work WHERE kind = 'note' AND source_ref = ? AND status = 'done' "
                       "ORDER BY done_at DESC LIMIT 1", (path,)).fetchone()
    if not row:
        return False
    p = Path(path)
    try:
        top = subprocess.run(["git", "-C", str(p.parent), "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        if not top:
            return False
        rel = str(p.resolve().relative_to(Path(top).resolve()))
        revs = subprocess.run(["git", "-C", top, "log", f"-{max_revs}", "--format=%H", "--", rel], capture_output=True,
                              text=True, timeout=30).stdout.split()
        for rev in revs:
            text = subprocess.run(["git", "-C", top, "show", f"{rev}:{rel}"], capture_output=True, timeout=30).stdout
            text = text.decode("utf-8", "replace")
            if hashlib.sha1(text.encode("utf-8", "replace")).hexdigest() == row[0]:
                remember(conn, path, row[0], text)
                return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return False
