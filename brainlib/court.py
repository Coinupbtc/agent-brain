"""Court: disputed facts get settled by a judge that sees both sides' evidence, instead of waiting for the owner.

2026-11-19: 536 facts (275 pairs) sat "disputed"; in 17 days the owner settled none by hand (one page edit ever) and the
Gazette's Needs You carried "N remembered facts disagree" every morning. Most pairs are not real contradictions: two
measurements under different conditions, two different A/B runs on one day, or an older state that a newer one
replaced. The judge sees both statements with kinds, dates, how often each was seen and from whom (the owner's own words /
an AI's report / a note) with the verbatim quotes, and answers per pair:

  both_true   different things, conditions or times: both stand (dispute cleared)
  a_replaced  A was true and B is true now (the world changed): A becomes history (superseded, relation changed)
  b_replaced  the same the other way round
  a_wrong     A was never right (B has better evidence: the owner's words, a measurement): A superseded, relation corrected
  b_wrong     the same the other way round
  unsure      stays disputed

Nothing is deleted: the loser stays searchable as history with the judge's reason ('court' event). Pairs about the owner,
people, career or money that the judge cannot settle stay for the owner (the brief's Needs You), with the judge's lean.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, db, llm

log = logging.getLogger("brain")

VERDICTS = ["both_true", "a_replaced", "b_replaced", "a_wrong", "b_wrong", "unsure"]
OWNER_TOPICS = ("you", "people", "career", "money", "projects")

SYSTEM = """You settle disagreements in a personal memory. Each case shows two facts, A and B, that were flagged as disagreeing, with their dates and evidence: who said it (OWNER = the human's own words, AI = an assistant's report, NOTE = a written note) and the exact quote.
For each case give a kind and, when one side loses, which one (loser = a or b):
- kind both_true, loser none: they are about different things, different conditions, different measurements or different times, so both can be true (most flagged pairs are like this).
- kind outdated: the loser WAS true earlier and the other fact describes how things are NOW (the world changed: a newer setting, version, plan, status). The loser must be the older fact.
- kind wrong: the loser was never right; the other has clearly better evidence (the owner's own words beat an AI's claim; a measurement beats a guess; a confirmed result beats a plan; a date that falls on an impossible weekday or arithmetic that does not add up is wrong).
- kind unsure, loser none: you cannot tell from what is shown.
Check before you answer: say in the reason which fact (A or B) is the newer one and which loses, and make loser match it.
Rules: an event or decision that happened stays true (it can only be wrong, never outdated); a dated record of what was known or decided at the time ("as of <date> X was unverified") stays true; never pick a side on a guess; prefer both_true when the facts can be read as compatible. A recurring thing (a monthly data print, a daily price, a weekly report, a version, a benchmark run) seen at two different dates is usually two different occurrences: both_true, unless one fact's own numbers or dates are impossible. Give a short reason that names the deciding evidence, and a lean (a / b / none) for unsure cases."""


def schema() -> dict:
    return {"type": "object", "properties": {"rulings": {"type": "array", "items": {
        "type": "object",
        "properties": {"case": {"type": "integer"}, "reason": {"type": "string"},
                       "kind": {"type": "string", "enum": ["both_true", "outdated", "wrong", "unsure"]},
                       "loser": {"type": "string", "enum": ["a", "b", "none"]},
                       "lean": {"type": "string", "enum": ["a", "b", "none"]}},
        "required": ["case", "reason", "kind", "loser", "lean"], "additionalProperties": False}}},
        "required": ["rulings"], "additionalProperties": False}


def pairs(conn, limit: int = 10**6) -> list[tuple]:
    """Live disputed pairs (both sides still disputed), most recently touched first; no pair already ruled 'unsure'
    on the same evidence (a pair is retried when either side gains evidence)."""
    out, seen = [], set()
    rows = conn.execute("SELECT e.fact_id, e.detail FROM events e JOIN facts f ON f.id = e.fact_id "
                        "WHERE e.event = 'disputed' AND f.status IN ('active', 'disputed') "
                        "ORDER BY f.status = 'disputed' DESC, f.updated_at DESC").fetchall()
    for fid, detail in rows:
        try:
            other = json.loads(detail).get("with")
        except (ValueError, AttributeError):
            continue
        if not other:
            continue
        key = tuple(sorted((fid, other)))
        if key in seen:
            continue
        seen.add(key)
        a = conn.execute("SELECT * FROM facts WHERE id = ?", (key[0],)).fetchone()
        b = conn.execute("SELECT * FROM facts WHERE id = ?", (key[1],)).fetchone()
        if not _live_pair(a, b):
            continue
        if _ruled_unsure(conn, a, b):
            continue
        out.append((a, b))
        if len(out) >= limit:
            break
    return out


def _live_pair(a, b) -> bool:
    """Both facts still stand and at least one is disputed (a fact disputed with two rivals stays disputed for the
    second pair after the first pair is ruled both_true)."""
    return bool(a and b and a["status"] in ("active", "disputed") and b["status"] in ("active", "disputed")
                and "disputed" in (a["status"], b["status"]))


def _evidence_sig(conn, fid: str) -> str:
    return str(conn.execute("SELECT COUNT(*), MAX(added_at) FROM evidence WHERE fact_id = ?", (fid,)).fetchone()[:])


def _ruled_unsure(conn, a, b) -> bool:
    sig = _evidence_sig(conn, a["id"]) + "|" + _evidence_sig(conn, b["id"])
    for (d,) in conn.execute("SELECT detail FROM events WHERE fact_id = ? AND event = 'court'", (a["id"],)):
        try:
            x = json.loads(d)
        except ValueError:
            continue
        if x.get("with") == b["id"] and x.get("verdict") == "unsure" and x.get("sig") == sig:
            return True
    return False


def _side(conn, f, label: str) -> list[str]:
    when = f"since {f['valid_from']}" if f["valid_from"] else f"first seen {db.local_date(f['first_seen'])}"
    if f["valid_to"]:
        when += f" until {f['valid_to']}"
    lines = [f"{label} ({f['topic']}, {f['kind']}, {when}, last seen {db.local_date(f['last_seen'])}, "
             f"{f['n_sources']} source(s)): {f['statement']}" + (f" Why: {f['why']}" if f["why"] else "")]
    ev = conn.execute("SELECT role, source_ref, ts, quote FROM evidence WHERE fact_id = ? ORDER BY ts DESC LIMIT 3",
                      (f["id"],)).fetchall()
    for e in ev:
        who = {"user": "OWNER", "assistant": "AI"}.get(e["role"] or "", "NOTE")
        src = (e["source_ref"] or "").rsplit("/", 1)[-1][:60]
        lines.append(f"    {who} {db.local_date(e['ts']) if e['ts'] else ''} {src}: \"{(e['quote'] or '')[:220]}\"")
    return lines


def _ask(rows: list[tuple[int, list[str]]]) -> dict | None:
    """One model call for a few cases (thread-safe: no database access)."""
    user = "\n\n".join(f"Case {i}:\n" + "\n".join(lines) for i, lines in rows)
    user += f"\n\nReturn one ruling for each of the cases {[i for i, _ in rows]}."
    if config.POLITE:
        llm.wait_polite(max_s=600)
    try:
        out, _ = llm.chat_json(SYSTEM, user, schema(), name="rulings", effort=config.COURT_EFFORT, max_tokens=10000)
        return out
    except llm.LLMDown:
        raise
    except llm.LLMError as e:
        log.warning("court: model failed: %s", e)
        return None


def _eff_date(f) -> str:
    return (f["valid_from"] or "")[:10] or db.local_date(f["first_seen"])


def verdict_of(ruling: dict, a=None, b=None) -> str:
    """kind + loser -> one of VERDICTS. (2026-11-19: with single labels like "a_replaced" the judge once picked the
    label that superseded the NEWER fact while its own reason said the opposite; kind + loser + a date check fix that.)
    Accepts the older single-label form too."""
    kind, loser = ruling.get("kind"), ruling.get("loser")
    if kind is None and ruling.get("verdict") in VERDICTS:          # older form
        v = ruling["verdict"]
    elif kind == "both_true":
        v = "both_true"
    elif kind in ("outdated", "wrong") and loser in ("a", "b"):
        v = f"{loser}_{'replaced' if kind == 'outdated' else 'wrong'}"
    else:
        v = "unsure"
    if v in ("a_replaced", "b_replaced") and a is not None and b is not None:
        lose, win = (a, b) if v == "a_replaced" else (b, a)
        if _eff_date(lose) > _eff_date(win):    # "outdated" must be the older fact: a contradiction -> no action
            v = "unsure"
    return v


def _apply(conn, a, b, ruling: dict) -> str:
    v = verdict_of(ruling, a, b)
    # an event/decision cannot be "replaced" (it happened); the model may only call it wrong
    if v == "a_replaced" and a["kind"] in ("event", "decision"):
        v = "both_true"
    if v == "b_replaced" and b["kind"] in ("event", "decision"):
        v = "both_true"
    # pinned facts (owner's word) are never auto-superseded
    if (v in ("a_replaced", "a_wrong") and a["pinned"]) or (v in ("b_replaced", "b_wrong") and b["pinned"]):
        v = "unsure"
    now = db.now_utc()
    reason = (ruling.get("reason") or "")[:300]
    sig = _evidence_sig(conn, a["id"]) + "|" + _evidence_sig(conn, b["id"])
    for f, other in ((a, b), (b, a)):
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (f["id"], now, "court", json.dumps({"with": other["id"], "verdict": v, "lean": ruling.get("lean"),
                                                         "reason": reason, "sig": sig})))
    if v == "unsure":
        return v
    if v == "both_true":
        for f in (a, b):
            conn.execute("UPDATE facts SET status = 'active', updated_at = ? WHERE id = ? AND status = 'disputed'",
                         (now, f["id"]))
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (f["id"], now, "undisputed", json.dumps({"by": "court", "reason": reason})))
        return v
    loser, winner = (a, b) if v in ("a_replaced", "a_wrong") else (b, a)
    relation = "changed" if v.endswith("replaced") else "corrected"
    end = (winner["valid_from"] or db.local_date(winner["first_seen"])) if relation == "changed" else None
    conn.execute("UPDATE facts SET status = 'superseded', superseded_by = ?, relation = ?, "
                 "valid_to = COALESCE(valid_to, ?), updated_at = ? WHERE id = ?",
                 (winner["id"], relation, end, now, loser["id"]))
    conn.execute("UPDATE facts SET status = 'active', updated_at = ? WHERE id = ? AND status = 'disputed'",
                 (now, winner["id"]))
    conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                 (loser["id"], now, "superseded", json.dumps({"by": winner["id"], "relation": relation,
                                                              "court": v, "reason": reason})))
    conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                 (winner["id"], now, "undisputed", json.dumps({"by": "court", "over": loser["id"], "reason": reason})))
    return v


def run(conn=None, max_pairs: int | None = None, deadline: float | None = None, workers: int | None = None,
        per_call: int = 3) -> dict:
    """Rule on up to `max_pairs` live disputes (model calls on `workers` streams; writes on this thread)."""
    conn = conn or db.open_db()
    workers = workers or config.SETTLE_WORKERS
    todo = pairs(conn, limit=max_pairs or 10**6)
    counts = {v: 0 for v in VERDICTS}
    t0 = time.time()
    cases = [todo[i:i + per_call] for i in range(0, len(todo), per_call)]
    judged = 0
    for start in range(0, len(cases), max(1, workers) * 2):
        if deadline and time.time() > deadline:
            break
        wave = cases[start:start + max(1, workers) * 2]
        # build prompts on this thread (sqlite connections are per-thread), call the model on the pool
        prompts = []
        for case in wave:
            rows = [(i, _side(conn, a, "A") + _side(conn, b, "B")) for i, (a, b) in enumerate(case)]
            prompts.append(rows)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            outs = list(pool.map(lambda rows: None if (deadline and time.time() > deadline) else _ask(rows), prompts))
        for case, out in zip(wave, outs):
            if not out:
                continue
            rulings = {r.get("case"): r for r in out.get("rulings") or [] if isinstance(r.get("case"), int)}
            for i, (a, b) in enumerate(case):
                r = rulings.get(i)
                if not r:
                    continue
                cur_a = conn.execute("SELECT * FROM facts WHERE id = ?", (a["id"],)).fetchone()
                cur_b = conn.execute("SELECT * FROM facts WHERE id = ?", (b["id"],)).fetchone()
                if not _live_pair(cur_a, cur_b):
                    continue
                counts[_apply(conn, cur_a, cur_b, r)] += 1
                judged += 1
            conn.commit()
    if judged:
        db.bump_generation(conn)
        conn.commit()
    left = conn.execute("SELECT COUNT(*) FROM facts WHERE status = 'disputed'").fetchone()[0]
    out = {"pairs": len(todo), "ruled": judged, **{k: v for k, v in counts.items() if v}, "disputed_left": left,
           "s": round(time.time() - t0, 1)}
    log.info("court: %s", json.dumps(out))
    return out


def owner_cases(conn, limit: int = 3) -> list[dict]:
    """Disputes the judge could not settle that the owner should see (their life, people, career, money)."""
    rows = conn.execute(
        f"""SELECT f.id, f.topic, f.subject, f.statement, e.detail FROM facts f JOIN events e ON e.fact_id = f.id
            WHERE f.status = 'disputed' AND e.event = 'court' AND f.topic IN ({','.join('?' * len(OWNER_TOPICS))})
            ORDER BY e.ts DESC""", OWNER_TOPICS).fetchall()
    out, seen = [], set()
    for r in rows:
        try:
            d = json.loads(r["detail"])
        except ValueError:
            continue
        key = tuple(sorted((r["id"], d.get("with") or "")))
        if key in seen:
            continue
        seen.add(key)                      # only the NEWEST ruling of a pair counts
        if d.get("verdict") != "unsure":
            continue
        other = conn.execute("SELECT statement FROM facts WHERE id = ?", (d.get("with"),)).fetchone()
        out.append({"id": r["id"], "topic": r["topic"], "subject": r["subject"], "statement": r["statement"],
                    "other_id": d.get("with"), "other": other["statement"] if other else "",
                    "lean": d.get("lean"), "reason": d.get("reason")})
        if len(out) >= limit:
            break
    return out


def archive_stale_non_owner(conn, older_than_days: int = 30) -> dict:
    """Move stale (>N days) disputed facts outside OWNER_TOPICS with no recent recall cleanly to dormant."""
    cutoff = f"-{int(older_than_days)} days"
    ph = ",".join("?" * len(OWNER_TOPICS))
    rows = conn.execute(
        f"""SELECT f.id, f.topic, f.subject FROM facts f
            WHERE f.status = 'disputed' AND f.topic NOT IN ({ph})
              AND f.updated_at < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)
              AND NOT EXISTS (
                SELECT 1 FROM events e WHERE e.fact_id = f.id AND e.event = 'recalled'
                  AND e.ts >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)
              )""",
        (*OWNER_TOPICS, cutoff, cutoff),
    ).fetchall()
    now = db.now_utc()
    for r in rows:
        conn.execute("UPDATE facts SET status = 'dormant', updated_at = ? WHERE id = ?", (now, r["id"]))
        conn.execute(
            "INSERT INTO events(fact_id, ts, event, detail) VALUES (?, ?, 'auto_archived_dispute', ?)",
            (r["id"], now, json.dumps({"older_than_days": older_than_days, "topic": r["topic"]})),
        )
    if rows:
        db.bump_generation(conn)
        conn.commit()
    left = conn.execute("SELECT COUNT(*) FROM facts WHERE status = 'disputed'").fetchone()[0]
    return {"archived": len(rows), "disputed_left": int(left)}
