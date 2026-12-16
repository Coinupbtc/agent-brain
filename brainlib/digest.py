"""Gist layer: one short, dated paragraph per subject the memory knows a lot about.

Human memory keeps the gist of a thing and reaches for details on demand. Facts stay the unit of truth
(dated, sourced, never overwritten); a digest is a view over a subject's current facts and recent history,
rebuilt only when that set changes. Agents get it first when a question lands on one subject (the hook block
had room for six loose facts about "owner's job search" out of 146); pages show it above the fact list.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter

from . import config, db, llm
from .redact import has_secret

log = logging.getLogger("brain")

SYSTEM = """You write the short memory summary a person keeps about one thing they know a lot about. You get the subject, today's date, the current facts about it (each with the date it became true) and a few replaced facts (history).
Write ONE paragraph of at most {max_chars} characters, plain English, no bullets, no headings, no preamble:
- Lead with what is true now: the latest state, exact numbers, names, versions, dates.
- Then the key history, only if the facts show a change: what changed and when (absolute dates, YYYY-MM-DD).
- Then what is open: plans, disputes, lessons the facts carry.
Rules: use only the facts given; keep exact numbers, dates and names; write "the owner" with they/them, never he/she; no speculation, no filler such as "this subject is about"; if the facts are too thin or too mixed to summarize honestly, return an empty string."""

_GENDERED = re.compile(r"\bowner\b[^.;]{0,80}?\b(he|him|his|himself|she|her|hers|herself)\b", re.I)


def schema() -> dict:
    return {"type": "object", "properties": {"digest": {"type": "string"}}, "required": ["digest"],
            "additionalProperties": False}


def _since(f) -> str:
    return (f["valid_from"] or "")[:10] or db.local_date(f["first_seen"])


def _sha(conn, subject: str) -> str:
    """Hash the exact active/disputed + top-6 history set that _material() summarizes (case-insensitive)."""
    act_ids = [f"{r[0]}:{r[1]}" for r in conn.execute(
        "SELECT id, status FROM facts WHERE lower(trim(subject)) = lower(trim(?)) "
        "AND status IN ('active','disputed') ORDER BY id", (subject,))]
    hist_ids = [r[0] for r in conn.execute(
        "SELECT id FROM facts WHERE lower(trim(subject)) = lower(trim(?)) "
        "AND status = 'superseded' AND relation IN ('changed', 'corrected', 'ended') "
        "ORDER BY COALESCE(valid_to, substr(first_seen, 1, 10)) DESC LIMIT 6", (subject,))]
    return hashlib.sha1("|".join(act_ids + ["H"] + sorted(hist_ids)).encode()).hexdigest()[:16]


def canonical_subject(conn, subject: str) -> str:
    """Most frequent casing of `subject` among active/disputed facts."""
    row = conn.execute(
        "SELECT subject FROM facts WHERE lower(trim(subject)) = lower(trim(?)) "
        "AND status IN ('active', 'disputed') GROUP BY subject ORDER BY COUNT(*) DESC, length(subject) ASC LIMIT 1",
        (subject,)).fetchone()
    return row[0] if row else subject.strip()


def merge_case_subjects(conn) -> dict:
    """Merge exact case-colliding subjects in facts and deduplicate digests. Safe and idempotent."""
    groups = conn.execute(
        "SELECT lower(trim(subject)) AS k FROM facts WHERE status <> 'retired' "
        "GROUP BY k HAVING COUNT(DISTINCT subject) > 1").fetchall()
    merged_groups = updated_facts = 0
    for (k,) in groups:
        canon = conn.execute(
            "SELECT subject FROM facts WHERE lower(trim(subject)) = ? AND status <> 'retired' "
            "GROUP BY subject ORDER BY SUM(CASE WHEN status IN ('active','disputed') THEN 1 ELSE 0 END) DESC, "
            "COUNT(*) DESC LIMIT 1", (k,)).fetchone()[0]
        n = conn.execute(
            "UPDATE facts SET subject = ? WHERE lower(trim(subject)) = ? AND subject <> ?",
            (canon, k, canon)).rowcount
        if n:
            merged_groups += 1
            updated_facts += n
    # Deduplicate case-colliding digests, keeping the newest non-empty row under canonical casing
    dgroups = conn.execute(
        "SELECT lower(trim(subject)) AS k FROM digests GROUP BY k HAVING COUNT(*) > 1").fetchall()
    deduped_digests = 0
    for (k,) in dgroups:
        rows = conn.execute(
            "SELECT subject, updated_at, text FROM digests WHERE lower(trim(subject)) = ? "
            "ORDER BY (text <> '') DESC, updated_at DESC", (k,)).fetchall()
        keep = rows[0]["subject"]
        for r in rows[1:]:
            conn.execute("DELETE FROM digests WHERE subject = ?", (r["subject"],))
            deduped_digests += 1
        canon = canonical_subject(conn, keep)
        if canon != keep:
            conn.execute("UPDATE OR IGNORE digests SET subject = ? WHERE subject = ?", (canon, keep))
    if updated_facts or deduped_digests:
        conn.commit()
    return {"merged_groups": merged_groups, "updated_facts": updated_facts, "deduped_digests": deduped_digests}


def candidates(conn, limit: int) -> list[tuple[str, str]]:
    """(subject, sha) for subjects with enough current facts whose digest is missing or stale, hottest first."""
    rows = conn.execute(
        """SELECT lower(trim(subject)) AS k, COUNT(*) AS n, MAX(last_seen) AS seen FROM facts
           WHERE status IN ('active', 'disputed') GROUP BY k HAVING n >= ? ORDER BY seen DESC""",
        (config.DIGEST_MIN_FACTS,)).fetchall()
    have = {r["subject"].strip().lower(): r["sha"] for r in conn.execute("SELECT subject, sha FROM digests")}
    out = []
    for r in rows:
        k = r["k"]
        sha = _sha(conn, k)
        if have.get(k) == sha:
            continue
        out.append((canonical_subject(conn, k), sha))
        if len(out) >= limit:
            break
    return out


def _material(conn, subject: str, max_chars: int = 14_000) -> tuple[str, list[str], str]:
    act = conn.execute(
        """SELECT * FROM facts WHERE lower(trim(subject)) = lower(trim(?)) AND status IN ('active', 'disputed')
           ORDER BY COALESCE(valid_from, substr(first_seen, 1, 10)) DESC, first_seen DESC LIMIT 40""",
        (subject,)).fetchall()
    hist = conn.execute(
        """SELECT * FROM facts WHERE lower(trim(subject)) = lower(trim(?)) AND status = 'superseded'
           AND relation IN ('changed', 'corrected', 'ended')
           ORDER BY COALESCE(valid_to, substr(first_seen, 1, 10)) DESC LIMIT 6""", (subject,)).fetchall()
    lines = ["Current facts:"]
    for f in act:
        flag = " [disputed: another source disagrees]" if f["status"] == "disputed" else ""
        lines.append(f"- (since {_since(f)}, {f['kind']}){flag} {f['statement']}"
                     + (f" Why: {f['why']}" if f["why"] else ""))
    if hist:
        lines.append("Replaced facts (history):")
        for f in hist:
            lines.append(f"- ({_since(f)} → {f['valid_to'] or '?'}) {f['statement']}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0]
    topic = Counter(f["topic"] for f in act).most_common(1)[0][0] if act else "other"
    return text, [f["id"] for f in act], topic


def compose(subject: str, text: str, effort=None) -> str:
    """The model's paragraph for one subject's material (thread-safe: no database access). '' = declined/unsafe."""
    eff = effort if effort is not None else config.DIGEST_EFFORT
    mt = 1500 if eff in (None, "none", 0, "0") else 4096
    user = f"Subject: {subject}\nToday: {db.today_local()}\n\n{text}\n\nReturn the summary as JSON."
    out, _ = llm.chat_json(SYSTEM.format(max_chars=config.DIGEST_CHARS), user, schema(), name="digest",
                           effort=eff, max_tokens=mt, temperature=0.2)
    d = " ".join((out.get("digest") or "").split())
    if len(d) > config.DIGEST_CHARS:
        cut = d[: config.DIGEST_CHARS]
        if ". " in cut:
            d = cut.rsplit(". ", 1)[0] + "."
        else:
            d = d[: config.DIGEST_CHARS - 1].rstrip(" .,;:") + "."
    if len(d) < 40 or _GENDERED.search(d) or has_secret(d):
        if d:
            log.warning("digest: dropped for %r (%s)", subject, "gendered" if _GENDERED.search(d) else "short/secret")
        d = ""
    return d


def store(conn, subject: str, sha: str, d: str, ids: list[str], topic: str) -> None:
    conn.execute(
        """INSERT INTO digests(subject, topic, text, n_facts, fact_ids, sha, as_of, updated_at, model)
           VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(subject) DO UPDATE SET topic=excluded.topic, text=excluded.text,
           n_facts=excluded.n_facts, fact_ids=excluded.fact_ids, sha=excluded.sha, as_of=excluded.as_of,
           updated_at=excluded.updated_at, model=excluded.model""",
        (subject, topic, d, len(ids), json.dumps(ids), sha, db.today_local(), db.now_utc(), llm.model_id()))
    conn.commit()


def write_one(conn, subject: str, sha: str, effort: str | None = None) -> str:
    """Build and store the digest for one subject. Returns the text ('' when the model declined)."""
    text, ids, topic = _material(conn, subject)
    d = compose(subject, text, effort)
    store(conn, subject, sha, d, ids, topic)
    return d


def run(max_subjects: int | None = None, deadline: float | None = None, subject: str | None = None,
        workers: int = 1) -> dict:
    """(Re)write stale digests. Model calls run on `workers` streams (each polite); writes stay on this thread."""
    from concurrent.futures import ThreadPoolExecutor
    conn = db.open_db()
    if subject:
        todo = [(subject, _sha(conn, subject))]
    else:
        todo = candidates(conn, max_subjects or config.DIGEST_MAX)
    made = empty = failed = 0
    t0 = time.time()
    jobs = []
    for subj, sha in todo:
        text, ids, topic = _material(conn, subj)
        jobs.append((subj, sha, text, ids, topic))

    def one(job):
        subj, sha, text, ids, topic = job
        if deadline and time.time() > deadline:
            return job, None, None
        if config.POLITE:
            llm.wait_polite(max_s=600)
        try:
            return job, compose(subj, text), None
        except llm.LLMDown as e:
            return job, None, e
        except llm.LLMError as e:
            log.warning("digest: %r failed: %s", subj, e)
            return job, None, "failed"

    down = None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for job, d, err in pool.map(one, jobs):
            if isinstance(err, llm.LLMDown):
                down = err
                continue
            if err == "failed":
                failed += 1
                continue
            if d is None:
                continue
            subj, sha, _, ids, topic = job
            store(conn, subj, sha, d, ids, topic)
            if d:
                made += 1
            else:
                empty += 1
    if made:
        db.bump_generation(conn)
        conn.commit()
    if down is not None and not made:
        raise down
    return {"candidates": len(todo), "made": made, "empty": empty, "failed": failed, "s": round(time.time() - t0, 1)}


def get(conn, subject: str) -> dict | None:
    r = conn.execute(
        "SELECT subject, topic, text, n_facts, as_of FROM digests "
        "WHERE lower(trim(subject)) = lower(trim(?)) AND text <> '' ORDER BY updated_at DESC LIMIT 1",
        (subject,)).fetchone()
    return dict(r) if r else None


def for_recall(conn, facts: list[dict], min_share: int = 3) -> dict | None:
    """The digest of the subject most of the top facts belong to, if that subject dominates the answer."""
    if not facts:
        return None
    counts = Counter((f.get("subject") or "").strip().lower() for f in facts if f.get("subject"))
    if not counts:
        return None
    key, n = counts.most_common(1)[0]
    if n < min_share:
        return None
    subject = next(f["subject"] for f in facts if (f.get("subject") or "").strip().lower() == key)
    return get(conn, subject)
