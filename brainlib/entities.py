"""Canonical entity registry, alias resolution, and retroactive subject consolidation."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict

from . import db

# ---- normalization ------------------------------------------------------------------------

_WRAPPER_WORDS = {
    "the", "a", "an", "printer", "laptop", "project", "system", "service", "cron",
    "script", "app", "game", "site", "bot", "repo", "tool", "pipeline", "server",
    "lane", "stack",
}

_VERSION_PATTERNS = [
    re.compile(r"v\d+(?:\.\d+)*", re.IGNORECASE),
    re.compile(r"\b(?:node|spark|pair|rank|pi|rtx|v)\s*[-]?\d+(?:\.\d+)*\b", re.IGNORECASE),
    re.compile(r"\b20\d{2}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d+\.\d+\b"),
    re.compile(r"\b(?:1017|1214|27b|35b|4b|9b)\b", re.IGNORECASE),
]


def _version_sig(name: str) -> tuple[str, ...]:
    """Extract normalized version/generation/node/model/date identifiers."""
    found: set[str] = set()
    for pat in _VERSION_PATTERNS:
        for m in pat.finditer(name or ""):
            found.add(m.group(0).strip().lower().replace(" ", ""))
    return tuple(sorted(found))


_GENERIC_STEMS = {"owner", "owners", "s", "my", "user", "house", "box", "local", "main", "new", "old"}


def _norm_key(name: str) -> str:
    """Lowercase, strip leading articles and trailing generic suffixes only. '' if too generic/short."""
    s = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
    if not s:
        return ""
    tokens = s.split()
    while tokens and tokens[0] in ("the", "a", "an"):
        tokens.pop(0)
    while len(tokens) > 1 and tokens[-1] in _WRAPPER_WORDS:
        # Never strip the last substantive noun after possessive/generic stems (e.g., "owner's laptop" vs "owner's system")
        rem = [t for t in tokens[:-1] if t not in _GENERIC_STEMS]
        if not rem:
            break
        tokens.pop()
    substantive = [t for t in tokens if t not in _GENERIC_STEMS]
    if not substantive:
        return ""
    out = " ".join(tokens).strip()
    if len(out) < 4 or out.isdigit():
        return ""
    return out


# ---- alias resolution ---------------------------------------------------------------------

def resolve_alias(conn: sqlite3.Connection, subject: str, topic: str | None = None) -> str:
    """Look up subject in entity_aliases (topic-scoped when topic provided); return canonical else subject."""
    if not subject:
        return subject
    key = subject.strip().lower()
    if topic:
        row = conn.execute(
            "SELECT e.canonical FROM entity_aliases a JOIN entities e ON e.id = a.entity_id "
            "WHERE a.alias_norm = ? AND a.topic = ?",
            (key, topic),
        ).fetchone()
        return row[0] if row else subject
    row = conn.execute(
        "SELECT e.canonical FROM entity_aliases a JOIN entities e ON e.id = a.entity_id "
        "WHERE a.alias_norm = ? ORDER BY a.created_at DESC LIMIT 1",
        (key,),
    ).fetchone()
    return row[0] if row else subject


def canonical_list(conn: sqlite3.Connection, limit: int = 80) -> list[str]:
    """Top canonical entity names ordered by active fact count for prompt grounding."""
    rows = conn.execute(
        "SELECT f.subject FROM facts f WHERE f.status IN ('active','disputed','dormant') "
        "GROUP BY f.subject HAVING COUNT(*) >= 3 ORDER BY COUNT(*) DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [r[0] for r in rows]


# ---- consolidation ------------------------------------------------------------------------

def _subject_counts(conn: sqlite3.Connection) -> dict[tuple[str, str], dict]:
    rows = conn.execute(
        "SELECT subject, topic, COUNT(*) AS n, "
        "SUM(CASE WHEN status IN ('active','disputed','dormant') THEN 1 ELSE 0 END) AS n_active "
        "FROM facts GROUP BY subject, topic"
    ).fetchall()
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        out[(r["subject"], r["topic"])] = {
            "n": int(r["n"]),
            "n_active": int(r["n_active"] or 0),
        }
    return out


def _pick_canonical(members: list[str], counts: dict[tuple[str, str], dict], topic: str) -> str:
    def key(s: str):
        c = counts.get((s, topic), {})
        return (-(c.get("n_active", 0)), -(c.get("n", 0)), len(s), s.lower())
    return sorted(members, key=key)[0]


def _vec_cos(a: bytes, b: bytes) -> float:
    import struct
    try:
        va = struct.unpack(f"{len(a) // 4}f", a)
        vb = struct.unpack(f"{len(b) // 4}f", b)
    except Exception:
        return 0.0
    if len(va) != len(vb) or not va:
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = sum(x * x for x in va) ** 0.5
    nb = sum(y * y for y in vb) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _subject_vec(conn: sqlite3.Connection, subject: str, topic: str) -> bytes | None:
    row = conn.execute(
        "SELECT v.vec FROM vecs v JOIN facts f ON f.rid = v.rid "
        "WHERE f.subject = ? AND f.topic = ? AND f.status IN ('active','disputed','dormant') LIMIT 1",
        (subject, topic),
    ).fetchone()
    return row[0] if row else None


def consolidate_subjects(
    conn: sqlite3.Connection,
    ix=None,
    dry_run: bool = False,
    max_merges: int = 500,
    use_embeddings: bool = False,
    min_cos: float = 0.88,
) -> dict:
    """Merge alias subjects into canonical entities. Returns a summary dict."""
    counts = _subject_counts(conn)
    active_pairs = [(s, topic) for (s, topic), c in counts.items() if c["n_active"] > 0]

    # Phase 1: exact normalized-key + version-signature clusters within a topic.
    buckets: dict[tuple[str, str, tuple[str, ...]], list[str]] = defaultdict(list)
    for s, topic in active_pairs:
        nk = _norm_key(s)
        if not nk:
            continue
        buckets[(topic, nk, _version_sig(s))].append(s)

    merges: list[tuple[str, str, int, str]] = []  # (old, canonical, n_facts, topic)
    merged_set: set[tuple[str, str]] = set()
    clusters = 0

    for (topic, _nk, _sig), members in buckets.items():
        if len(members) < 2:
            continue
        canonical = _pick_canonical(members, counts, topic)
        clusters += 1
        for m in members:
            if m == canonical or (m, topic) in merged_set:
                continue
            if len(merges) >= max_merges:
                break
            merges.append((m, canonical, counts[(m, topic)]["n"], topic))
            merged_set.add((m, topic))
        if len(merges) >= max_merges:
            break

    # Phase 2: embedding similarity for single-fact subjects against multi-fact canonicals.
    if use_embeddings and ix is not None and len(merges) < max_merges:
        canon_by_topic: dict[str, list[str]] = defaultdict(list)
        for (s, topic), c in counts.items():
            if c["n"] >= 3 and (s, topic) not in merged_set:
                canon_by_topic[topic].append(s)
        for s, topic in active_pairs:
            if len(merges) >= max_merges:
                break
            if (s, topic) in merged_set or counts[(s, topic)]["n"] != 1:
                continue
            nk = _norm_key(s)
            if not nk:
                continue
            sig = _version_sig(s)
            toks = {t for t in nk.split() if len(t) >= 4}
            if not toks:
                continue
            vs = _subject_vec(conn, s, topic)
            if vs is None:
                continue
            best = None
            best_cos = 0.0
            for cand in canon_by_topic.get(topic, []):
                if _version_sig(cand) != sig:
                    continue
                cnk = _norm_key(cand)
                if not cnk or not (toks & {t for t in cnk.split() if len(t) >= 4}):
                    continue
                vc = _subject_vec(conn, cand, topic)
                if vc is None:
                    continue
                cos = _vec_cos(vs, vc)
                if cos >= min_cos and cos > best_cos:
                    best, best_cos = cand, cos
            if best is not None:
                merges.append((s, best, counts[(s, topic)]["n"], topic))
                merged_set.add((s, topic))

    facts_repointed = 0
    if not dry_run and merges:
        now = db.now_utc()
        for old, canonical, n_facts, topic in merges:
            # upsert entity (topic-scoped)
            conn.execute(
                "INSERT INTO entities(canonical, topic, created_at, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(canonical, topic) DO UPDATE SET updated_at = excluded.updated_at",
                (canonical, topic, now, now),
            )
            ent_id = conn.execute(
                "SELECT id FROM entities WHERE canonical = ? AND topic = ?", (canonical, topic)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO entity_aliases(alias_norm, topic, alias_raw, entity_id, confidence, source, created_at) "
                "VALUES (?, ?, ?, ?, 1.0, 'consolidate', ?) "
                "ON CONFLICT(alias_norm, topic) DO UPDATE SET entity_id = excluded.entity_id, "
                "alias_raw = excluded.alias_raw, source = excluded.source",
                (old.strip().lower(), topic, old, ent_id, now),
            )
            cur = conn.execute(
                "UPDATE facts SET subject = ? WHERE subject = ? AND topic = ?",
                (canonical, old, topic),
            )
            facts_repointed += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            conn.execute("DELETE FROM digests WHERE subject = ?", (old,))
            conn.execute(
                "INSERT INTO events(fact_id, ts, event, detail) VALUES (NULL, ?, 'entity_merge', ?)",
                (now, json.dumps({"old": old, "canonical": canonical, "n_facts": n_facts})),
            )
        db.bump_generation(conn)
        conn.commit()

    samples = [(o, c, n) for (o, c, n, _t) in merges[:15]]
    return {
        "clusters": clusters,
        "merged_subjects": len(merges),
        "facts_repointed": facts_repointed,
        "dry_run": dry_run,
        "samples": samples,
    }


def stats(conn: sqlite3.Connection) -> dict:
    """Registry and subject counts."""
    entities = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
    aliases = conn.execute("SELECT COUNT(*) FROM entity_aliases").fetchone()[0]
    active_subjects = conn.execute(
        "SELECT COUNT(DISTINCT subject) FROM facts WHERE status IN ('active','disputed','dormant')"
    ).fetchone()[0]
    single = conn.execute(
        "SELECT COUNT(*) FROM (SELECT subject FROM facts "
        "WHERE status IN ('active','disputed','dormant') GROUP BY subject HAVING COUNT(*) = 1)"
    ).fetchone()[0]
    return {
        "entities": int(entities),
        "entity_aliases": int(aliases),
        "active_subjects": int(active_subjects),
        "single_fact_subjects": int(single),
    }