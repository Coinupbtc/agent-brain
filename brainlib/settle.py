"""Cascade: when a fact changes, states that depended on the old one may be stale too.

Example: chat moved GLM -> ds41, so "GLM's live image on :8888 is v0.6.0" is no longer current even
though no source said so. For each change since the last run, collect current *state/plan* facts that
were recorded while the old fact held (same sources, or close in meaning) and ask the model which ones
the change made out of date. Only a clear "no" retires a fact into history (superseded, never deleted).
Events, decisions and lessons are never touched: a world change doesn't un-happen them.
"""
from __future__ import annotations

import json
import logging
import re

from . import config, db, embed, llm
from .index import VecIndex

log = logging.getLogger("brain")

SYSTEM = """You keep a person's memory current. One fact in it changed: the OLD fact stopped being true and the NEW fact replaced it. Below are other facts that were recorded while the OLD fact was true. For each, decide if it is still true now that the NEW fact holds:
- "no": the change makes it false or out of date (for example it describes the old setup, version or choice as the current one).
- "yes": the change does not affect it (different thing, history, or still valid).
- "unsure": you cannot tell from what is given.
Judge only from the facts shown. Give a short reason."""

STATE_KINDS = ("state", "plan", "preference")
_FID = re.compile(r"\bf[0-9a-f]{8}\b")


def _fid(v) -> str:
    """Models sometimes echo the whole list label ('f1234abcd (recorded …)'): keep just the id."""
    m = _FID.search(str(v or ""))
    return m.group(0) if m else ""


def schema() -> dict:
    return {"type": "object", "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"fact": {"type": "string"}, "still_true": {"type": "string", "enum": ["yes", "no", "unsure"]},
                       "reason": {"type": "string"}},
        "required": ["fact", "still_true", "reason"], "additionalProperties": False}}},
        "required": ["verdicts"], "additionalProperties": False}


def _eff_date(f) -> str:
    return (f["valid_from"] or "")[:10] or db.local_date(f["first_seen"])


def _candidates(conn, ix: VecIndex, old, new, k: int = 12) -> list:
    # 2026-11-28 audit: use the earlier of valid_from and first_seen so a backfilled historical note cannot
    # cascade-retire newer live facts recorded after the old event (Nov 20 audit: ~25% false cascade rate).
    cutoff_ts = new["first_seen"]
    cutoff_d = min(d for d in ((new["valid_from"] or "")[:10], db.local_date(new["first_seen"])) if d)
    seen, out = {old["id"], new["id"]}, []
    srcs = [r[0] for r in conn.execute("SELECT DISTINCT source_ref FROM evidence WHERE fact_id = ?", (old["id"],))]
    rows = []
    if srcs:
        rows += conn.execute(
            f"""SELECT DISTINCT f.* FROM facts f JOIN evidence e ON e.fact_id = f.id
                WHERE e.source_ref IN ({','.join('?' * len(srcs))}) AND f.status = 'active'
                AND f.kind IN ({','.join('?' * len(STATE_KINDS))}) AND f.first_seen <= ?
                AND COALESCE(substr(f.valid_from, 1, 10), substr(f.first_seen, 1, 10)) <= ?""",
            (*srcs, *STATE_KINDS, cutoff_ts, cutoff_d)).fetchall()
    if old["rid"] in ix.pos:
        for rid, _ in ix.search(ix.mat[ix.pos[old["rid"]]], k=k * 2, min_cos=0.55):
            f = conn.execute(f"SELECT * FROM facts WHERE rid = ? AND status = 'active' AND kind IN "
                             f"({','.join('?' * len(STATE_KINDS))}) AND first_seen <= ? "
                             f"AND COALESCE(substr(valid_from, 1, 10), substr(first_seen, 1, 10)) <= ?",
                             (rid, *STATE_KINDS, cutoff_ts, cutoff_d)).fetchone()
            if f is not None:
                rows.append(f)
    for f in rows:
        if f["id"] in seen or f["pinned"]:
            continue
        seen.add(f["id"])
        out.append(f)
        if len(out) >= k:
            break
    return out


_AFTER = "(o.updated_at > ? OR (o.updated_at = ? AND o.rid > ?))"


def _changes_since(conn, since: str, since_rid: int, limit: int) -> list:
    """Changes after the watermark (updated_at, rid). updated_at has one-second resolution and a cascade writes dozens
    of changes in the same second, so a timestamp-only watermark skipped the rest of a second for good whenever a
    batch ended inside it (the 80-a-night LIMIT had the same flaw)."""
    return conn.execute(
        f"""SELECT o.rid AS rid, o.id AS id, o.statement AS statement, o.valid_from AS valid_from,
                  o.valid_to AS valid_to, o.first_seen AS first_seen, o.updated_at AS updated_at,
                  n.id AS new_id, n.statement AS new_statement, n.valid_from AS new_from, n.first_seen AS new_seen
           FROM facts o JOIN facts n ON n.id = o.superseded_by
           WHERE o.relation = 'changed' AND {_AFTER} AND n.status IN ('active', 'disputed')
           ORDER BY o.updated_at, o.rid LIMIT ?""", (since, since, since_rid, limit)).fetchall()


def _parallel_judge(conn, jobs: list[tuple], workers: int, deadline: float | None,
                    mark_late: bool = False) -> tuple[int, int, int]:
    """jobs = [(change, new, candidates)]. Model calls run on `workers` threads (polite: each waits while anyone is
    queued at the engine); every database write happens here, on the caller's thread, in job order.
    Returns (checked, retired, judged_jobs). A job not judged (deadline / model failure) is not applied."""
    import time as _t
    from concurrent.futures import ThreadPoolExecutor

    def ask(job):
        ch, new, cands = job
        if deadline and _t.time() > deadline:
            return None
        if config.POLITE:
            llm.wait_polite(max_s=600)
        return _ask(ch, new, cands)

    checked = retired = judged = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(ask, jobs))
    for (ch, new, cands), out in zip(jobs, results):
        if out is None:
            continue
        judged += 1
        c, r = _apply(conn, ch, new, cands, out, mark_late=mark_late)
        checked, retired = checked + c, retired + r
    conn.commit()
    return checked, retired, judged


def run(conn=None, max_changes: int | None = None, deadline: float | None = None, workers: int | None = None,
        late_max_calls: int | None = None) -> dict:
    """Pass 1 (cascade) then pass 2 (late arrivals), both resumable and bounded by `deadline`.

    2026-11-19 rework (measured on the live store): pass 1 took 80 changes a night (~100-170 new ones arrive a day), so its
    watermark sat 8 days / 1,084 changes behind; pass 2's watermark was never written because the 1970 default pulled in
    every active state fact (18,400), more than its 40 groups a night could finish — so the SAME ~40 groups were
    re-judged every night for two weeks while the rest never were. Now: pass 1 walks changes in order in batches judged
    on `workers` streams, and the watermark moves after every finished batch; pass 2 checks only true late arrivals
    (a fact recorded AFTER the change it is related to was processed by pass 1, from evidence older than the change),
    each fact once ('late_checked' event), most-recalled first.
    """
    conn = conn or db.open_db()
    workers = workers or config.SETTLE_WORKERS
    import time as _t
    t0 = _t.time()
    ix = VecIndex.load(conn)
    since = db.meta_get(conn, "settle_at", "1970-01-01T00:00:00Z")
    since_rid = int(db.meta_get(conn, "settle_at_rid", "0") or 0)
    n_changes = checked = retired = 0
    batch = max(4, workers * 4)
    limit_total = max_changes if max_changes is not None else 10**9
    while n_changes < limit_total:
        if deadline and _t.time() > deadline:
            break
        changes = _changes_since(conn, since, since_rid, min(batch, limit_total - n_changes))
        if not changes:
            break
        jobs = []
        from datetime import date, timedelta
        stale_cut = (date.fromisoformat(db.today_local()) - timedelta(days=30)).isoformat()
        for ch in changes:
            new = conn.execute("SELECT * FROM facts WHERE id = ?", (ch["new_id"],)).fetchone()
            # Guard (Nov 20 audit): don't cascade-retire live facts from a backfilled change >30 days old
            if new is None or _eff_date(new) < stale_cut:
                continue
            cands = _candidates(conn, ix, ch, new)
            if cands:
                jobs.append((ch, new, cands))
        c, r, judged = _parallel_judge(conn, jobs, workers, deadline)
        checked, retired = checked + c, retired + r
        if judged < len(jobs):
            break  # deadline mid-batch: the watermark stays before this batch; the next run redoes it
        n_changes += len(changes)
        since, since_rid = changes[-1]["updated_at"], changes[-1]["rid"]
        db.meta_set(conn, "settle_at", since)
        db.meta_set(conn, "settle_at_rid", str(since_rid))
        conn.commit()
    lc, lr, lgroups, ljudged = _late_facts(conn, ix, deadline=deadline, workers=workers, max_calls=late_max_calls)
    checked, retired = checked + lc, retired + lr
    behind = conn.execute(
        f"""SELECT COUNT(*) FROM facts o JOIN facts n ON n.id = o.superseded_by WHERE o.relation = 'changed'
            AND {_AFTER} AND n.status IN ('active', 'disputed')""", (since, since, since_rid)).fetchone()[0]
    if retired:
        db.bump_generation(conn)
    conn.commit()
    log.info("settle: %d changes (%d still waiting) + %d/%d late groups, %d facts checked, %d now history, %.0fs",
             n_changes, behind, ljudged, lgroups, checked, retired, _t.time() - t0)
    return {"changes": n_changes, "changes_waiting": behind, "late_groups": lgroups, "late_judged": ljudged,
            "checked": checked, "retired": retired}


def _ask(ch, new, cands: list) -> dict | None:
    """The model's verdicts for one change (thread-safe: no database access)."""
    when_new = (new["valid_from"] or db.local_date(new["first_seen"]))
    lines = [f"OLD (true until {ch['valid_to'] or when_new}): {ch['statement']}",
             f"NEW (true since {when_new}): {new['statement']}", "", "Facts recorded while OLD was true:"]
    lines += [f"- {f['id']} (recorded {db.local_date(f['first_seen'])}): {f['statement']}" for f in cands]
    try:
        out, _ = llm.chat_json(SYSTEM, "\n".join(lines), schema(), name="verdicts",
                               effort=config.SETTLE_EFFORT, max_tokens=8000)
        return out
    except llm.LLMDown:
        raise   # the engine went away: stop here, the watermark stays before this batch
    except llm.LLMError as e:
        # a bad answer for THIS change (not the engine): skip it for good like before, or the watermark would
        # stall on it every night
        log.warning("settle: model failed on %s: %s", ch["id"], e)
        return {"verdicts": [], "failed": str(e)[:200]}


def _apply(conn, ch, new, cands: list, out: dict, mark_late: bool = False) -> tuple[int, int]:
    """Supersede the clear 'no's. Pass 2 also records each judged fact as late-checked (judged once)."""
    when_new = (new["valid_from"] or db.local_date(new["first_seen"]))
    ids = {f["id"] for f in cands}
    checked = retired = 0
    now = db.now_utc()
    for v in out.get("verdicts") or []:
        fid = _fid(v.get("fact"))
        if fid not in ids:
            continue
        ids.discard(fid)
        checked += 1
        if mark_late:
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (fid, now, "late_checked", json.dumps({"change": ch["id"], "verdict": v.get("still_true")})))
        if v.get("still_true") != "no":
            continue
        cur = conn.execute("SELECT status FROM facts WHERE id = ?", (fid,)).fetchone()
        if not cur or cur["status"] != "active":
            continue
        conn.execute("UPDATE facts SET status='superseded', superseded_by=?, relation='changed', "
                     "valid_to=COALESCE(valid_to, ?), updated_at=? WHERE id=?",
                     (new["id"], when_new, now, fid))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (fid, now, "superseded",
                      json.dumps({"by": new["id"], "cascade_from": ch["id"], "reason": (v.get("reason") or "")[:300]})))
        retired += 1
    return checked, retired


def _judge(conn, ch, new, cands: list) -> tuple[int, int]:
    """One change, judged and applied now (single-threaded callers and tests)."""
    if not cands:
        return 0, 0
    out = _ask(ch, new, cands)
    if out is None:
        return 0, 0
    c, r = _apply(conn, ch, new, cands, out)
    conn.commit()
    return c, r


def late_pairs(conn, ix: VecIndex) -> dict[str, list]:
    """change id -> late facts (rows) that arrived after that change was processed by pass 1.

    A late arrival: an active, unpinned state/plan/preference fact, not yet late-checked, whose evidence predates the
    NEW fact (it may describe the old state), recorded AFTER the change itself (so pass 1 never saw it), related to the
    change's OLD fact (cosine >= 0.55). Only changes pass 1 has processed count (the rest it will see itself). Each fact
    goes to its closest such change."""
    import numpy as np  # noqa: PLC0415
    settle_at = db.meta_get(conn, "settle_at", "1970-01-01T00:00:00Z")
    late = conn.execute(
        f"""SELECT f.*, (SELECT COUNT(*) FROM events ev WHERE ev.fact_id = f.id AND ev.event = 'recalled'
                         AND ev.ts > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days')) AS recalled_7d
            FROM facts f WHERE f.status = 'active' AND f.pinned = 0 AND f.kind IN ({','.join('?' * len(STATE_KINDS))})
            AND NOT EXISTS (SELECT 1 FROM events e WHERE e.fact_id = f.id AND e.event = 'late_checked')""",
        STATE_KINDS).fetchall()
    late = [f for f in late if f["rid"] in ix.pos]
    changes = conn.execute(
        """SELECT o.rid AS rid, o.id AS id, o.statement AS statement, o.valid_to AS valid_to, o.updated_at AS updated_at,
                  n.id AS new_id, n.first_seen AS new_seen
           FROM facts o JOIN facts n ON n.id = o.superseded_by
           WHERE o.relation = 'changed' AND n.status IN ('active', 'disputed') AND o.updated_at <= ?""",
        (settle_at,)).fetchall()
    changes = [c for c in changes if c["rid"] in ix.pos]
    if not late or not changes:
        return {}
    lm = np.vstack([ix.mat[ix.pos[f["rid"]]] for f in late])
    rec = np.array([f["recorded_at"] for f in late])
    seen = np.array([f["first_seen"] for f in late])
    best: dict[int, tuple[float, int]] = {}
    for i in range(0, len(changes), 256):   # bounded memory: 256 changes at a time
        part = changes[i:i + 256]
        sims = lm @ np.vstack([ix.mat[ix.pos[c["rid"]]] for c in part]).T
        for j, ch in enumerate(part):
            ok = (sims[:, j] >= 0.55) & (rec > ch["updated_at"]) & (seen <= ch["new_seen"])
            for k in np.nonzero(ok)[0]:
                if late[k]["id"] in (ch["id"], ch["new_id"]):
                    continue
                s = float(sims[k, j])
                if k not in best or s > best[k][0]:
                    best[k] = (s, i + j)
    groups: dict[str, list] = {}
    for k, (_, ci) in best.items():
        groups.setdefault(changes[ci]["id"], []).append(late[k])
    return groups


def _late_facts(conn, ix: VecIndex, deadline: float | None = None, workers: int = 1,
                max_calls: int | None = None) -> tuple[int, int, int, int]:
    """Pass 2. Returns (checked, retired, groups found, groups judged). Most-recalled facts are judged first."""
    groups = late_pairs(conn, ix)
    if not groups:
        return 0, 0, 0, 0
    jobs = []
    for chid, facts in groups.items():
        ch = conn.execute(
            """SELECT o.rid AS rid, o.id AS id, o.statement AS statement, o.valid_to AS valid_to,
                      n.id AS new_id FROM facts o JOIN facts n ON n.id = o.superseded_by WHERE o.id = ?""",
            (chid,)).fetchone()
        new = conn.execute("SELECT * FROM facts WHERE id = ?", (ch["new_id"],)).fetchone()
        facts = sorted(facts, key=lambda f: (-(f["recalled_7d"] or 0), -(f["activation"] or -99)))
        for i in range(0, len(facts), 12):   # big groups take several calls instead of dropping the rest
            jobs.append((ch, new, facts[i:i + 12]))
    jobs.sort(key=lambda j: (-max(f["recalled_7d"] or 0 for f in j[2]), -max(f["activation"] or -99 for f in j[2])))
    if max_calls is not None:
        jobs = jobs[:max_calls]
    checked = retired = judged = 0
    for b in range(0, len(jobs), max(4, workers * 4)):
        if deadline and __import__("time").time() > deadline:
            break
        c, r, j = _parallel_judge(conn, jobs[b:b + max(4, workers * 4)], workers, deadline, mark_late=True)
        checked, retired, judged = checked + c, retired + r, judged + j
    return checked, retired, len(groups), judged


# ---- reality check against the live stack ----------------------------------------------------------
REALITY = """You check an old memory against the live truth. LIVE is the current, authoritative description of the owner's AI stack (today). Below are older facts about the stack. For each, decide:
- "no": LIVE clearly contradicts it as a description of how things are NOW (for example a different model, port, engine or service is live now). A fact that was true in the past but describes the past setup as current counts as "no".
- "yes": LIVE agrees, or the fact is about something LIVE does not cover, or it is a lasting fact (a path, a rule, a measurement under stated conditions).
- "unsure": cannot tell.
Only answer "no" when the contradiction is clear. Give a short reason."""
REALITY_TOPICS = ("inference", "hermes", "hardware", "ops", "home-network", "memory", "media", "sites")


def _live_truth_digest(text: str, max_chars: int = 24000) -> str:
    """Compact live-truth view of CURRENT.md covering every non-history section (previously truncated at 9,000 chars,
    missing 87% of the file: House switch, Spark fleet, setups table, Hermes gateways, schedulers, Pi 5, etc.)."""
    if len(text) <= max_chars:
        return text
    parts = re.split(r"(?m)(?=^## )", text)
    kept: list[str] = []
    used = 0
    for part in parts:
        first = part.splitlines()[0].lower() if part.strip() else ""
        if "history" in first and "how setups" not in first:
            continue
        cap = 3500 if ("active mode" in first or "how setups" in first or "pair b" in first) else 2200
        chunk = part[:cap].rstrip()
        if len(part) > cap:
            chunk += "\n…(section trimmed)"
        if used + len(chunk) + 2 > max_chars:
            rem = max_chars - used - 20
            if rem > 300:
                kept.append(chunk[:rem].rstrip() + "\n…")
            break
        kept.append(chunk)
        used += len(chunk) + 2
    return "\n\n".join(kept)


def expire_past_valid_to(conn) -> int:
    """Deterministic hygiene: active state/plan/preference facts whose valid_to is already in the past become history."""
    today = db.today_local()
    now = db.now_utc()
    rows = conn.execute(
        f"SELECT id, valid_to FROM facts WHERE status = 'active' AND pinned = 0 "
        f"AND kind IN ({','.join('?' * len(STATE_KINDS))}) "
        f"AND valid_to IS NOT NULL AND length(valid_to) >= 10 AND substr(valid_to, 1, 10) < ?",
        (*STATE_KINDS, today)).fetchall()
    for r in rows:
        conn.execute("UPDATE facts SET status='superseded', relation='ended', updated_at=? WHERE id=? AND status='active'",
                     (now, r["id"]))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (r["id"], now, "superseded", json.dumps({"relation": "ended", "by": "valid_to", "valid_to": r["valid_to"]})))
    if rows:
        db.bump_generation(conn)
        conn.commit()
    return len(rows)


def _uncascade(conn, fid: str, now: str) -> int:
    """`fid` turned out outdated: facts the cascade retired *because of it* lose their reason — restore them so
    they are judged on their own (the reality check sees them again)."""
    n = 0
    victims = conn.execute("SELECT f.id, e.detail FROM facts f JOIN events e ON e.fact_id = f.id "
                           "WHERE f.superseded_by = ? AND f.status = 'superseded' AND e.event = 'superseded' "
                           "AND e.detail LIKE '%cascade_from%'", (fid,)).fetchall()
    # dated acts it had pushed aside as "older" (e.g. "timers were disabled on 07-08") stand again
    victims += conn.execute("SELECT id, '' FROM facts WHERE superseded_by = ? AND status = 'superseded' "
                            "AND relation = 'changed' AND kind IN ('event', 'decision')", (fid,)).fetchall()
    for (oid, detail) in {v[0]: v for v in victims}.values():
        conn.execute("UPDATE facts SET status='active', superseded_by=NULL, relation=NULL, valid_to=NULL, updated_at=? "
                     "WHERE id=?", (now, oid))
        conn.execute("DELETE FROM events WHERE fact_id = ? AND event = 'reality_checked'", (oid,))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (oid, now, "restored", json.dumps({"why": f"the fact that displaced it ({fid}) was itself outdated"})))
        n += 1
    return n


def reality_candidates(conn, max_facts: int = 150, live_changed_at: str | None = None) -> list:
    """Active stack-state facts due for checking against CURRENT.md, most-recalled first.

    A fact is due when it has not been checked in 30 days, OR when CURRENT.md changed AFTER its last check
    (for facts recalled in the last 14 days, or core stack topics checked > 1 day ago). This prevents a
    mode/topology switch from waiting up to 30 days to retire stale facts (2026-11-28 audit).
    """
    changed_cut = live_changed_at or "1970-01-01T00:00:00Z"
    return conn.execute(
        f"""SELECT f.*,
                   (SELECT COUNT(*) FROM events ev WHERE ev.fact_id = f.id AND ev.event = 'recalled'
                    AND ev.ts > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-7 days')) AS recalled_7d
            FROM facts f WHERE f.status = 'active' AND f.pinned = 0 AND f.kind IN ('state', 'plan')
            AND f.topic IN ({','.join('?' * len(REALITY_TOPICS))})
            AND f.first_seen < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 days')
            AND (
                NOT EXISTS (SELECT 1 FROM events e WHERE e.fact_id = f.id AND e.event = 'reality_checked'
                            AND e.ts > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-30 days'))
                OR (
                    ? > '2000-01-01'
                    AND COALESCE((SELECT MAX(e.ts) FROM events e WHERE e.fact_id = f.id AND e.event = 'reality_checked'), '') < ?
                    AND (
                        f.topic IN ('inference', 'hermes', 'hardware')
                        OR EXISTS (SELECT 1 FROM events ev WHERE ev.fact_id = f.id AND ev.event = 'recalled'
                                   AND ev.ts > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-14 days'))
                    )
                )
            )
            ORDER BY recalled_7d DESC, f.activation DESC, f.first_seen LIMIT ?""",
        (*REALITY_TOPICS, changed_cut, changed_cut, max_facts)).fetchall()


def reality_check(conn=None, max_facts: int = 150, batch: int = 15, ids: list[str] | None = None,
                  deadline: float | None = None) -> dict:
    """Old stack-state facts vs ~/.hermes/CURRENT.md (live truth). Contradicted ones become history."""
    import hashlib
    conn = conn or db.open_db()
    expired = expire_past_valid_to(conn)
    cur_path = config.HOME / ".hermes" / "CURRENT.md"
    try:
        raw_live = cur_path.read_text(errors="replace")
    except OSError:
        return {"skipped": "no CURRENT.md", "expired": expired}
    live = _live_truth_digest(raw_live)
    cur_sha = hashlib.sha1(raw_live.encode("utf-8", "replace")).hexdigest()[:16]
    prev_sha = db.meta_get(conn, "current_md_sha")
    if prev_sha and prev_sha != cur_sha:
        db.meta_set(conn, "current_md_changed_at", db.now_utc())
    db.meta_set(conn, "current_md_sha", cur_sha)
    conn.commit()
    changed_at = db.meta_get(conn, "current_md_changed_at")
    if ids:  # targeted audit of specific facts
        rows = conn.execute(f"SELECT * FROM facts WHERE status = 'active' AND id IN ({','.join('?' * len(ids))})",
                            tuple(ids)).fetchall()
    else:
        rows = reality_candidates(conn, max_facts, live_changed_at=changed_at)
    checked = retired = restored = 0
    today = db.today_local()
    import time as _t
    for i in range(0, len(rows), batch):
        if deadline and _t.time() > deadline:
            break
        part = rows[i:i + batch]
        user = (f"LIVE (as of {today}):\n<live>\n{live}\n</live>\n\nOlder facts:\n" +
                "\n".join(f"- {f['id']} (recorded {db.local_date(f['first_seen'])}): {f['statement']}" for f in part))
        try:
            out, _ = llm.chat_json(REALITY, user, schema(), name="verdicts", effort=config.REALITY_EFFORT,
                                   max_tokens=10000)
        except llm.LLMError as e:
            log.warning("reality: model failed: %s", e)
            continue
        part_ids = {f["id"] for f in part}
        verdicts = {_fid(v.get("fact")): v for v in out.get("verdicts") or [] if _fid(v.get("fact")) in part_ids}
        now = db.now_utc()
        for f in part:
            v = verdicts.get(f["id"])
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (f["id"], now, "reality_checked", json.dumps({"verdict": (v or {}).get("still_true")})))
            if not v:
                continue
            checked += 1
            if v.get("still_true") == "no":
                conn.execute("UPDATE facts SET status='superseded', relation='outdated', valid_to=COALESCE(valid_to, ?), "
                             "updated_at=? WHERE id=? AND status='active'", (today, now, f["id"]))
                conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                             (f["id"], now, "superseded",
                              json.dumps({"relation": "outdated", "by": "CURRENT.md", "reason": (v.get("reason") or "")[:300]})))
                retired += 1
                restored += _uncascade(conn, f["id"], now)
        conn.commit()
    if retired or restored:
        db.bump_generation(conn)
    conn.commit()
    log.info("reality: %d old stack facts checked against CURRENT.md, %d now history, %d cascade victims restored, %d expired",
             checked, retired, restored, expired)
    return {"candidates": len(rows), "checked": checked, "retired": retired, "restored": restored, "expired": expired}
