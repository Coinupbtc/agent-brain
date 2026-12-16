"""In-memory vector index over fact embeddings (rid -> unit vector)."""
from __future__ import annotations

import hashlib
import sqlite3

import numpy as np

from . import embed


def text_for(fact) -> str:
    """What gets embedded for a fact."""
    return f"{fact['subject']}: {fact['statement']}" + (f" Why: {fact['why']}" if fact["why"] else "")


def text_sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class VecIndex:
    def __init__(self, dim: int = 768):
        self.dim = dim
        self.rids: list[int] = []
        self.pos: dict[int, int] = {}
        self._cap = 0
        self._buf = np.zeros((0, dim), dtype=np.float32)
        self.mat = self._buf
        self.max_rid = 0
        self._statuses: tuple[str, ...] | None = None
        self._vec_gen = "0"

    @classmethod
    def load(cls, conn: sqlite3.Connection, statuses: tuple[str, ...] | None = None) -> "VecIndex":
        ix = cls()
        ix._statuses = statuses
        row_g = conn.execute("SELECT value FROM meta WHERE key = 'vec_reload_gen'").fetchone()
        ix._vec_gen = row_g[0] if row_g else "0"
        q = "SELECT v.rid, v.vec FROM vecs v JOIN facts f ON f.rid = v.rid"
        args: tuple = ()
        if statuses:
            q += f" WHERE f.status IN ({','.join('?' * len(statuses))})"
            args = statuses
        q += " ORDER BY v.rid"
        rows = conn.execute(q, args).fetchall()
        n = len(rows)
        if n:
            ix.rids = [r[0] for r in rows]
            ix.max_rid = ix.rids[-1]
            ix.pos = {rid: i for i, rid in enumerate(ix.rids)}
            cap = max(n + 256, int(n * 1.15))
            ix._cap = cap
            ix._buf = np.empty((cap, ix.dim), dtype=np.float32)
            expect = ix.dim * 4
            if all(len(r[1]) == expect for r in rows):
                raw = b"".join(r[1] for r in rows)
                ix._buf[:n] = np.frombuffer(raw, dtype=np.float32).reshape(n, ix.dim)
            else:
                for i, r in enumerate(rows):
                    ix._buf[i] = embed.from_blob(r[1])
            ix.mat = ix._buf[:n]
        return ix

    def _ensure_cap(self, need: int) -> None:
        if need <= self._cap:
            return
        new_cap = max(need + 256, self._cap * 2, 512)
        new_buf = np.empty((new_cap, self.dim), dtype=np.float32)
        n = len(self.rids)
        if n:
            new_buf[:n] = self._buf[:n]
        self._buf = new_buf
        self._cap = new_cap
        self.mat = self._buf[:n]

    def add(self, rid: int, vec: np.ndarray) -> None:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        if rid in self.pos:
            self._buf[self.pos[rid]] = v
            return
        idx = len(self.rids)
        self._ensure_cap(idx + 1)
        self._buf[idx] = v
        self.pos[rid] = idx
        self.rids.append(rid)
        self.mat = self._buf[: idx + 1]
        if rid > self.max_rid:
            self.max_rid = rid

    def refresh_delta(self, conn: sqlite3.Connection) -> tuple[int, bool]:
        """Incrementally append newly added vectors in <2 ms. Returns (added, needs_full_reload)."""
        if self._statuses is not None:
            return 0, True
        row_g = conn.execute("SELECT value FROM meta WHERE key = 'vec_reload_gen'").fetchone()
        vg = row_g[0] if row_g else "0"
        if vg != self._vec_gen:
            return 0, True
        total, max_r = conn.execute("SELECT COUNT(*), COALESCE(MAX(rid), 0) FROM vecs").fetchone()
        cur_n = len(self.rids)
        if total == cur_n and max_r <= self.max_rid:
            return 0, False
        if total < cur_n:
            return 0, True
        new_rows = conn.execute("SELECT rid, vec FROM vecs WHERE rid > ? ORDER BY rid", (self.max_rid,)).fetchall()
        if cur_n + len(new_rows) != total:
            return 0, True
        if new_rows:
            self._ensure_cap(cur_n + len(new_rows))
            for rid, blob in new_rows:
                self.add(rid, embed.from_blob(blob))
        return len(new_rows), False

    def search(self, vec: np.ndarray, k: int = 10, min_cos: float = 0.0,
               allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not self.rids:
            return []
        sims = self.mat @ vec.astype(np.float32)
        order = np.argsort(-sims)
        out = []
        for i in order:
            s = float(sims[i])
            if s < min_cos:
                break
            rid = self.rids[i]
            if allowed is not None and rid not in allowed:
                continue
            out.append((rid, s))
            if len(out) >= k:
                break
        return out


def ensure_vectors(conn: sqlite3.Connection, batch: int = 32) -> int:
    """Embed facts that have no (or a stale) vector. Returns how many were embedded."""
    rows = conn.execute("""SELECT f.rid, f.subject, f.statement, f.why, v.text_sha FROM facts f
                           LEFT JOIN vecs v ON v.rid = f.rid WHERE f.status <> 'retired'""").fetchall()
    todo = []
    updated_existing = False
    for r in rows:
        t = text_for(r)
        h = text_sha(t)
        if r["text_sha"] != h:
            if r["text_sha"] is not None:
                updated_existing = True
            todo.append((r["rid"], t, h))
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        vecs = embed.embed([t for _, t, _ in part])
        conn.executemany("INSERT INTO vecs(rid, model, text_sha, vec) VALUES (?,?,?,?) "
                         "ON CONFLICT(rid) DO UPDATE SET model=excluded.model, text_sha=excluded.text_sha, "
                         "vec=excluded.vec",
                         [(rid, embed.MODEL, h, embed.to_blob(v)) for (rid, _, h), v in zip(part, vecs)])
        conn.commit()
    if updated_existing:
        cur = conn.execute("SELECT value FROM meta WHERE key = 'vec_reload_gen'").fetchone()
        nxt = str((int(cur[0]) if cur else 0) + 1)
        conn.execute("INSERT INTO meta(key, value) VALUES ('vec_reload_gen', ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (nxt,))
        conn.commit()
    return len(todo)
