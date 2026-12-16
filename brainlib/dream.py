"""Dreams: at most a couple of real, non-obvious connections a night between things already known.

Pairs come from recently active facts × facts in other topics that are related but not obviously so
(moderate embedding similarity), including faded facts ("you may have forgotten…"). The model may
reject every pair; a quiet night is better than an invented insight.
"""
from __future__ import annotations

import json
import logging

from . import config, db, embed, llm
from .index import VecIndex

log = logging.getLogger("brain")

SYSTEM = """You help a person notice connections inside their own memory. You get numbered pairs of facts they already know, from different parts of their life and work. Pick at most {n} pairs where putting the two facts together gives something genuinely useful that they have probably not connected yet: a risk, an opportunity, a contradiction, a repeated pattern, something from one area that can be reused in the other, or a forgotten fact that matters now.

Rules:
- Use only what the two facts say. No outside facts, no invented numbers, no hype.
- Facts carry the date they were last seen; today is {today}. An older fact about how something is set up may be outdated: never suggest changing anything to match an old setup, and don't treat an old state as current.
- Never treat an old log finding (for example `deliver=notify-hook`) as the current configuration without current proof; a past observation is not proof of the present state.
- Never misread "no public files released" by an external author as "our local reference files are sitting unused"; those are different claims about different files.
- Write to the owner in plain English, addressing them as "you" (never he/she): "insight" is one or two sentences, "so_what" is one concrete next step or question.
- A weak, generic or obvious link is worse than nothing. If no pair is worth it, return an empty list."""


def schema() -> dict:
    return {"type": "object", "properties": {"dreams": {"type": "array", "items": {
        "type": "object",
        "properties": {"pair": {"type": "integer"},
                       "relation": {"type": "string", "enum": ["risk", "opportunity", "contradiction", "pattern",
                                                               "reuse", "reminder"]},
                       "insight": {"type": "string"}, "so_what": {"type": "string"}},
        "required": ["pair", "relation", "insight", "so_what"], "additionalProperties": False}}},
        "required": ["dreams"], "additionalProperties": False}


def candidate_pairs(conn, ix: VecIndex, limit: int = 24) -> list[tuple[float, dict, dict]]:
    # anchors = what is live in the owner's life now: evidence from the last 14 days, or recalled this week.
    # (recorded_at is useless here: a bootstrap records July facts today.)
    anchors = conn.execute(
        """SELECT * FROM facts WHERE status = 'active' AND (
             last_seen >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-14 days')
             OR id IN (SELECT fact_id FROM events WHERE event = 'recalled'
                       AND ts >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days')))
           ORDER BY COALESCE(activation, -9) DESC LIMIT 80""").fetchall()
    linked = {(a, b) for a, b in conn.execute("SELECT a, b FROM links")}
    pairs, uses = [], {}
    for a in anchors:
        if a["rid"] not in ix.pos:
            continue
        va = ix.mat[ix.pos[a["rid"]]]
        for rid, cos in ix.search(va, k=40, min_cos=0.42):
            if cos > 0.80:
                continue  # too close: same idea, not a connection
            b = conn.execute("SELECT * FROM facts WHERE rid = ? AND status IN ('active', 'dormant')", (rid,)).fetchone()
            if b is None or b["topic"] == a["topic"] or b["subject"].lower() == a["subject"].lower():
                continue
            # an old *state* may be stale; old lessons, preferences, decisions and events stay true
            if b["kind"] in ("state", "plan") and db.age_days(b["last_seen"]) > 45:
                continue
            if (a["id"], b["id"]) in linked or (b["id"], a["id"]) in linked:
                continue
            bonus = 1.1 if b["status"] == "dormant" else 1.0
            pairs.append((cos * bonus, dict(a), dict(b)))
    pairs.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for s, a, b in pairs:
        key = tuple(sorted((a["id"], b["id"])))
        if key in seen or uses.get(a["id"], 0) >= 2 or uses.get(b["id"], 0) >= 2:
            continue
        seen.add(key)
        uses[a["id"]] = uses.get(a["id"], 0) + 1
        uses[b["id"]] = uses.get(b["id"], 0) + 1
        out.append((s, a, b))
        if len(out) >= limit:
            break
    return out


def _verify_dream(conn, a: dict, b: dict, insight: str, so_what: str) -> tuple[bool, str]:
    """Read-only pre-save check: both facts still live, and no stale/false-positive claims."""
    for f in (a, b):
        row = conn.execute("SELECT status FROM facts WHERE id = ?", (f["id"],)).fetchone()
        if row is None or row["status"] not in ("active", "dormant"):
            return False, f"stale: fact {f['id']} no longer active/dormant"
    text = f"{insight} {so_what}".lower()
    if "deliver=notify-hook" in text or "no delivery target resolved" in text:
        jobs_path = config.HOME / ".hermes/profiles/orchestrator/cron/jobs.json"
        try:
            jobs = json.loads(jobs_path.read_text())
        except Exception:
            jobs = []
        if isinstance(jobs, dict):
            jobs = jobs.get("jobs", [])
        bare = 0
        for j in jobs or []:
            if not isinstance(j, dict):
                continue
            if j.get("enabled", True) is False:
                continue
            if j.get("deliver") == "notify-hook":
                bare += 1
        if bare == 0:
            return False, "stale: 0 enabled jobs use bare deliver=notify-hook"
    sa = (a.get("statement") or "").lower()
    sb = (b.get("statement") or "").lower()
    claims_unused = ("sitting unused" in text) or ("unreleased" in text)
    if claims_unused:
        no_files = ("no files" in sa and "released" in sa) or ("no files" in sb and "released" in sb)
        handoff = any(k in s for s in (sa, sb) for k in ("handoff", "reference folder", "reference files"))
        if no_files and handoff:
            return False, "false-positive: external unreleased files != unused local reference"
    return True, "verified"


def run(n: int = 2) -> dict:
    conn = db.open_db()
    ix = VecIndex.load(conn, statuses=("active", "dormant"))
    pairs = candidate_pairs(conn, ix)
    if len(pairs) < 3:
        return {"pairs": len(pairs), "dreams": 0, "note": "not enough recent material"}
    lines = []
    for i, (_, a, b) in enumerate(pairs):
        fa = f"[{a['topic']}, {a['kind']}, last seen {db.local_date(a['last_seen'])}] {a['statement']}"
        fb = (f"[{b['topic']}, {b['kind']}, last seen {db.local_date(b['last_seen'])}] {b['statement']}"
              + (" (faded: not mentioned for months)" if b["status"] == "dormant" else ""))
        lines.append(f"Pair {i}:\n  A: {fa}\n  B: {fb}")
    out, _ = llm.chat_json(SYSTEM.format(n=n, today=db.today_local()), "\n\n".join(lines) + "\n\nReturn your picks as JSON.", schema(),
                           name="dreams", effort=config.DREAM_EFFORT, max_tokens=6000, temperature=0.4)
    made, rejected = [], []
    for d in (out.get("dreams") or [])[:n]:
        i = d.get("pair")
        if not isinstance(i, int) or not 0 <= i < len(pairs):
            continue
        _, a, b = pairs[i]
        ins, sw = " ".join((d.get("insight") or "").split()), " ".join((d.get("so_what") or "").split())
        if len(ins) < 20:
            continue
        ok, note = _verify_dream(conn, a, b, ins, sw)
        if not ok:
            rejected.append({"a": a["id"], "b": b["id"], "reason": note})
            continue
        now = db.now_utc()
        conn.execute("INSERT OR IGNORE INTO links(a, b, relation, insight, so_what, created_at, origin, status, verified_note, updated_at) "
                     "VALUES (?,?,?,?,?,?,'dream','open',?,?)",
                     (a["id"], b["id"], d.get("relation"), ins, sw, now, note, now))
        made.append({"a": a["id"], "b": b["id"], "relation": d.get("relation"), "insight": ins, "so_what": sw})
    conn.commit()
    log.info("dream: %d pairs considered, %d kept, %d rejected", len(pairs), len(made), len(rejected))
    return {"pairs": len(pairs), "dreams": len(made), "made": made, "rejected": len(rejected), "rejected_detail": rejected}


def set_status(conn, link_id: int, status: str, note: str = '') -> bool:
    if status not in ('open', 'accepted', 'dismissed', 'done'):
        return False
    now = db.now_utc()
    if note:
        cur = conn.execute("UPDATE links SET status = ?, verified_note = ?, updated_at = ? WHERE id = ?",
                           (status, note, now, link_id))
    else:
        cur = conn.execute("UPDATE links SET status = ?, updated_at = ? WHERE id = ?",
                           (status, now, link_id))
    conn.commit()
    return cur.rowcount > 0


def list_dreams(conn, status: str | None = 'open', limit: int = 20) -> list[dict]:
    if status is None or status == 'all':
        rows = conn.execute("SELECT * FROM links WHERE origin = 'dream' ORDER BY created_at DESC LIMIT ?",
                            (limit,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM links WHERE origin = 'dream' AND status = ? ORDER BY created_at DESC LIMIT ?",
                            (status, limit)).fetchall()
    return [dict(r) for r in rows]