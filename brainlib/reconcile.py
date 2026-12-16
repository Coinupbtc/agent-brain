"""Merge candidate facts into memory: add / same / update / refine / older / conflict / skip.

Neighbors come from embeddings + subject search. Clear cases skip the model; ambiguous ones go to
the model in one batched, schema-enforced call. Applying is serialized by a lock and re-checks for
facts added by other workers since the neighbor snapshot.
"""
from __future__ import annotations

import json
import re
import secrets
import sqlite3
import threading

import numpy as np

from . import config, db, embed, llm
from .index import VecIndex, text_for, text_sha

ACTIONS = ["add", "same", "update", "refine", "older", "conflict", "skip"]
ADD_BELOW = 0.62        # no neighbor this similar -> plain add, no model call
RACE_SAME = 0.95        # apply-time re-check against facts other workers just added
APPLY_LOCK = threading.Lock()

SYSTEM = """You maintain a personal memory made of facts. Candidate facts arrive from a dated source. For each candidate, compare it with the existing facts listed under it and choose exactly one action:
- add: new information that no existing fact covers.
- same: an existing fact already says this, maybe in other words. target = that fact's id.
- update: the world changed. The existing fact WAS true; the candidate is true NOW and replaces it (for example a setting, version, owner, status or plan that changed). target = the replaced fact. Only when the candidate is newer.
- refine: the candidate says EVERYTHING the existing fact says plus more detail (a strict superset), and nothing changed in the world. If the candidate leaves out any detail of the existing fact, choose add instead. target = that fact.
- older: the candidate describes an earlier state that a newer existing fact already replaced. target = that newer fact.
- conflict: the candidate and an existing fact disagree about the same thing at the same time, and you cannot tell which is right. target = that fact.
- skip: the candidate adds nothing worth keeping.
Facts about different things are not conflicts; both can be true. Numbers measured under different conditions (other model, date, setting) are both true: add. When unsure between update and add, choose add: a wrong update hides a true fact. Use the dates to decide what is newer. Give a short reason."""


def schema() -> dict:
    return {"type": "object", "properties": {"decisions": {"type": "array", "items": {
        "type": "object",
        "properties": {"candidate": {"type": "integer"}, "action": {"type": "string", "enum": ACTIONS},
                       "target": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["candidate", "action", "target", "reason"], "additionalProperties": False}}},
        "required": ["decisions"], "additionalProperties": False}


_STOP = set("the a an and or of to in on at by for from with as is are was were be been it its this that these those "
            "which who when where while into than then also only not no yes all any each both more most other such own "
            "same so very can will would should could may might must has have had does did done about over under after "
            "before since until".split())


def _tokens(s: str) -> set[str]:
    s = s.lower()
    raw = set(re.findall(r"[a-z][a-z0-9_.:/-]{3,}", s)) | set(re.findall(r"\d[\d.,:/x-]*", s))
    return {t.strip(".,:") for t in raw if t.strip(".,:") not in _STOP}


def coverage(a: str, b: str) -> float:
    """Share of a's specific words (names, numbers, terms) that also appear in b."""
    ta = _tokens(a)
    return len(ta & _tokens(b)) / len(ta) if ta else 1.0


REFINE_MIN_COVER = 0.6   # a refine may hide the old fact only if the new one contains most of it
SAME_MIN_COVER = 0.3     # a "same" that shares almost nothing with its target is new information


def new_id(conn: sqlite3.Connection) -> str:
    while True:
        fid = "f" + secrets.token_hex(4)
        if not conn.execute("SELECT 1 FROM facts WHERE id = ?", (fid,)).fetchone():
            return fid


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w:.%/-]+", " ", s.lower()).split())


def _eff_date(valid_from: str | None, seen: str | None) -> str:
    return (valid_from or "")[:10] or (db.local_date(seen) if seen else "")


def _fact_line(f: sqlite3.Row) -> str:
    when = f"since {f['valid_from']}" if f["valid_from"] else f"seen {db.local_date(f['first_seen'])}"
    if f["valid_to"]:
        when += f" until {f['valid_to']}"
    return (f"- {f['id']} [{f['status']}, {when}, recorded from a source of {db.local_stamp(f['first_seen'])}, "
            f"last seen {db.local_stamp(f['last_seen'])}] "
            f"({f['topic']}) {f['subject']} — \"{f['statement']}\"")


def neighbors(conn: sqlite3.Connection, ix: VecIndex, cand: dict, vec: np.ndarray, k: int = 6) -> list[tuple[sqlite3.Row, float]]:
    hits = dict(ix.search(vec, k=k + 4, min_cos=0.45))
    # subject match catches same-thing facts written very differently
    toks = [t for t in re.findall(r"[A-Za-z0-9.:]+", cand["subject"]) if len(t) > 1][:6]
    if toks:
        q = " ".join('"' + t.replace('"', "") + '"' for t in toks)
        try:
            for (rid,) in conn.execute("SELECT rowid FROM facts_fts WHERE subject MATCH ? LIMIT 5", (q,)):
                if rid not in hits and rid in ix.pos:
                    hits[rid] = float(ix.mat[ix.pos[rid]] @ vec)
        except sqlite3.OperationalError:
            pass
    rows = []
    for rid, cos in sorted(hits.items(), key=lambda x: -x[1])[: k + 2]:
        f = conn.execute("SELECT * FROM facts WHERE rid = ? AND status <> 'retired'", (rid,)).fetchone()
        if f:
            rows.append((f, cos))
    return rows[:k]


def decide(cands: list[dict], neigh: list[list[tuple[sqlite3.Row, float]]], src_header: str,
           effort: str | None = None) -> list[dict]:
    """One decision per candidate. Clear cases are decided locally."""
    decisions: list[dict | None] = [None] * len(cands)
    ask = []
    for i, (c, ns) in enumerate(zip(cands, neigh)):
        if not ns or ns[0][1] < ADD_BELOW:
            decisions[i] = {"action": "add", "target": "", "reason": "no similar fact", "by": "rule"}
            continue
        exact = next((f for f, _ in ns if _norm(f["statement"]) == _norm(c["statement"])), None)
        if exact is not None:
            decisions[i] = {"action": "same", "target": exact["id"], "reason": "identical statement", "by": "rule"}
            continue
        ask.append(i)
    for b in range(0, len(ask), 6):  # smaller batches prevent 12k thinking runaways on dsgb10
        _ask_model(cands, neigh, ask[b:b + 6], src_header, effort, decisions)
    for i in range(len(decisions)):
        if decisions[i] is None:  # model skipped it: never lose a fact silently
            decisions[i] = {"action": "add", "target": "", "reason": "no model decision", "by": "fallback"}
    return decisions  # type: ignore[return-value]


def _ask_model(cands, neigh, ask, src_header, effort, decisions) -> None:
    if ask:
        lines = [f"Source: {src_header}", ""]
        for i in ask:
            c = cands[i]
            vf = f", valid_from {c['valid_from']}" if c["valid_from"] else ""
            vt = f", valid_to {c['valid_to']}" if c["valid_to"] else ""
            lines.append(f"Candidate {i} (source time {db.local_stamp(c['ts'])}{vf}{vt}): ({c['topic']}) "
                         f"{c['subject']} — \"{c['statement']}\"")
            lines.append("  Existing facts:")
            lines += ["  " + _fact_line(f) for f, _ in neigh[i]]
            lines.append("")
        lines.append(f"Return one decision for each of the candidates {ask}.")
        out, _ = llm.chat_json(SYSTEM, "\n".join(lines), schema(), name="decisions",
                               effort=effort or config.JUDGE_EFFORT, max_tokens=6000)
        for d in out.get("decisions") or []:
            i = d.get("candidate")
            if isinstance(i, int) and i in ask and decisions[i] is None:
                valid_targets = {f["id"] for f, _ in neigh[i]}
                act = d.get("action")
                m = re.search(r"\bf[0-9a-f]{8}\b", str(d.get("target") or ""))
                tgt = m.group(0) if m else ""
                if act not in ACTIONS:
                    act = "add"
                if act not in ("add", "skip") and tgt not in valid_targets:
                    act, tgt = "add", ""
                decisions[i] = {"action": act, "target": tgt, "reason": (d.get("reason") or "")[:300], "by": "model"}


# ---- applying ---------------------------------------------------------------------------------
def _event(conn, fid: str, event: str, detail: dict | str) -> None:
    conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                 (fid, db.now_utc(), event, detail if isinstance(detail, str) else json.dumps(detail)))


def _evidence(conn, fid: str, c: dict) -> bool:
    cur = conn.execute("INSERT OR IGNORE INTO evidence(fact_id, source_ref, ts, quote, role, added_at) "
                       "VALUES (?,?,?,?,?,?)", (fid, c["source_ref"], c["ts"], c["quote"], c["role"], db.now_utc()))
    return cur.rowcount > 0


def insert_fact(conn, c: dict, status: str, origin: str = "extract", pinned: int = 0,
                superseded_by: str | None = None, relation: str | None = None,
                valid_to: str | None = None) -> tuple[str, int]:
    fid = new_id(conn)
    now = db.now_utc()
    cur = conn.execute(
        """INSERT INTO facts(id, topic, subject, statement, kind, why, valid_from, valid_to, first_seen, last_seen,
             recorded_at, updated_at, status, superseded_by, relation, confidence, origin, pinned, n_sources)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
        (fid, c["topic"], c["subject"], c["statement"], c["kind"], c["why"], c["valid_from"] or None,
         valid_to or c["valid_to"] or None, c["ts"], c["ts"], now, now, status, superseded_by, relation,
         c["confidence"], origin, pinned))
    _evidence(conn, fid, c)
    return fid, cur.lastrowid


def _reinforce(conn, f: sqlite3.Row, c: dict) -> None:
    new = _evidence(conn, f["id"], c)
    first = min(f["first_seen"], c["ts"])
    last = max(f["last_seen"], c["ts"])
    conf = min(0.99, max(f["confidence"], c["confidence"]) + (0.02 if new else 0))
    status = "active" if f["status"] == "dormant" else f["status"]
    conn.execute("UPDATE facts SET first_seen=?, last_seen=?, confidence=?, status=?, updated_at=?, "
                 "n_sources = (SELECT COUNT(DISTINCT source_ref) FROM evidence WHERE fact_id = ?) WHERE id = ?",
                 (first, last, conf, status, db.now_utc(), f["id"], f["id"]))
    if f["status"] == "dormant":
        _event(conn, f["id"], "revived", {"source": c["source_ref"]})
    _event(conn, f["id"], "reinforced", {"source": c["source_ref"], "new_evidence": new})


def _canonical_subject(conn: sqlite3.Connection, ix: VecIndex, c: dict, v: np.ndarray,
                       target: sqlite3.Row | None, act: str) -> str:
    """Reuse existing subject names instead of coining 1-fact variants (2026-11-28 audit: 18,602 1-fact subjects)."""
    subj = (c.get("subject") or "").strip()
    if not subj:
        return subj
    # 0. Explicit alias table lookup (entities.py) before any fuzzy matching
    try:
        from . import entities
        resolved = entities.resolve_alias(conn, subj, topic=c.get("topic"))
        if resolved and resolved != subj:
            return resolved
    except Exception:  # noqa: BLE001
        pass
    # 1. Exact case-insensitive match against existing active/disputed facts
    row = conn.execute(
        "SELECT subject FROM facts WHERE lower(trim(subject)) = lower(trim(?)) "
        "AND status IN ('active', 'disputed') GROUP BY subject ORDER BY COUNT(*) DESC LIMIT 1",
        (subj,)).fetchone()
    if row:
        return row[0]
    # 2. On update/refine, inherit target's subject when same topic so replacement chains stay unified
    if target is not None and act in ("update", "refine", "older") and target["topic"] == c["topic"]:
        return target["subject"]
    # 3. If brand-new subject string and a very close neighbor (cos >= 0.80, same topic) has an established
    #    subject (>= 3 active facts), snap to that established subject instead of creating an orphan.
    for rid, cos in ix.search(v, k=3, min_cos=0.80):
        f = conn.execute("SELECT subject, topic FROM facts WHERE rid = ? AND status IN ('active','disputed')",
                         (rid,)).fetchone()
        if f is None or f["topic"] != c["topic"]:
            continue
        cnt = conn.execute("SELECT COUNT(*) FROM facts WHERE lower(trim(subject)) = lower(trim(?)) "
                           "AND status IN ('active','disputed')", (f["subject"],)).fetchone()[0]
        if cnt >= 3:
            return f["subject"]
    return subj


def apply(conn: sqlite3.Connection, ix: VecIndex, cands: list[dict], vecs: np.ndarray,
          decisions: list[dict], snapshot_rid: int) -> dict:
    """Write decisions. Caller holds APPLY_LOCK. Returns counts."""
    counts = {a: 0 for a in ACTIONS}
    counts["race_same"] = 0
    for c, v, d in zip(cands, vecs, decisions):
        c = dict(c)
        act, tgt = d["action"], d["target"]
        target = conn.execute("SELECT * FROM facts WHERE id = ?", (tgt,)).fetchone() if tgt else None
        if tgt and target is None:
            act, target = "add", None
        # another worker may have added the same fact after our neighbor snapshot
        if act in ("add", "update", "refine", "conflict"):
            for rid, cos in ix.search(v, k=3, min_cos=RACE_SAME):
                if rid > snapshot_rid:
                    twin = conn.execute("SELECT * FROM facts WHERE rid = ?", (rid,)).fetchone()
                    if twin is not None and twin["topic"] == c["topic"]:
                        act, target = "same", twin
                        counts["race_same"] += 1
                        break
        # audit 2026-11-02: 32/37 model "refines" dropped details of the old fact. Hiding a true fact needs proof.
        if act == "refine" and target is not None and coverage(target["statement"], c["statement"]) < REFINE_MIN_COVER:
            act = "add"
            d = {**d, "reason": f"{d.get('reason', '')} [guard: refine kept both, coverage "
                                f"{coverage(target['statement'], c['statement']):.2f}]"}
        if act == "same" and target is not None and coverage(c["statement"], target["statement"]) < SAME_MIN_COVER:
            act = "add"
            d = {**d, "reason": f"{d.get('reason', '')} [guard: 'same' shares too little; added]"}
        # something that happened stays true: an event is never "replaced", a newer fact stands beside it
        if act == "update" and target is not None and target["kind"] == "event":
            act = "add"
        if act == "older" and c["kind"] == "event":
            act = "add"
        cand_date = _eff_date(c["valid_from"], c["ts"])
        if act == "update" and target is not None:
            tgt_date = _eff_date(target["valid_from"], target["first_seen"])
            if cand_date and tgt_date and cand_date < tgt_date:
                act = "older"  # the model had the direction backwards
        if act in ("update", "refine") and target is not None and target["pinned"]:
            act = "conflict" if cand_date > db.local_date(target["recorded_at"]) else "skip"
        if act in ("add", "update", "refine", "older", "conflict"):
            c["subject"] = _canonical_subject(conn, ix, c, v, target, act)
        detail = {"action": act, "by": d.get("by"), "reason": d.get("reason"), "source": c["source_ref"]}

        if act == "skip":
            counts["skip"] += 1
            continue
        if act == "same":
            _reinforce(conn, target, c)
            counts["same"] += 1
            continue
        if act == "add":
            # a state/plan/preference with an end date is history; an event that ended still happened
            ended = bool(c["valid_to"] and c["valid_to"] < db.today_local() and c["kind"] in ("state", "plan", "preference"))
            status = "superseded" if ended else "active"
            fid, rid = insert_fact(conn, c, status, relation="ended" if status == "superseded" else None)
        elif act == "update":
            fid, rid = insert_fact(conn, c, "active")
            end = c["valid_from"] or db.local_date(c["ts"])
            conn.execute("UPDATE facts SET status='superseded', superseded_by=?, relation='changed', "
                         "valid_to=COALESCE(valid_to, ?), updated_at=? WHERE id=?",
                         (fid, end, db.now_utc(), target["id"]))
            _event(conn, target["id"], "superseded", {"by": fid, "relation": "changed", **detail})
        elif act == "refine":
            c2 = dict(c)
            c2["valid_from"] = c["valid_from"] or (target["valid_from"] or "")
            fid, rid = insert_fact(conn, c2, "active")
            conn.execute("UPDATE facts SET first_seen=MIN(first_seen, ?) WHERE id=?", (target["first_seen"], fid))
            conn.execute("INSERT OR IGNORE INTO evidence(fact_id, source_ref, ts, quote, role, added_at) "
                         "SELECT ?, source_ref, ts, quote, role, added_at FROM evidence WHERE fact_id=?",
                         (fid, target["id"]))
            conn.execute("UPDATE facts SET n_sources=(SELECT COUNT(DISTINCT source_ref) FROM evidence "
                         "WHERE fact_id=?) WHERE id=?", (fid, fid))
            conn.execute("UPDATE facts SET status='superseded', superseded_by=?, relation='refined', updated_at=? "
                         "WHERE id=?", (fid, db.now_utc(), target["id"]))
            _event(conn, target["id"], "superseded", {"by": fid, "relation": "refined", **detail})
        elif act == "older":
            end = target["valid_from"] or db.local_date(target["first_seen"])
            fid, rid = insert_fact(conn, c, "superseded", superseded_by=target["id"], relation="changed",
                                   valid_to=c["valid_to"] or end)
        elif act == "conflict":
            fid, rid = insert_fact(conn, c, "disputed")
            if target["status"] == "active":
                conn.execute("UPDATE facts SET status='disputed', updated_at=? WHERE id=?",
                             (db.now_utc(), target["id"]))
            _event(conn, target["id"], "disputed", {"with": fid, **detail})
        else:
            continue
        conn.execute("INSERT INTO vecs(rid, model, text_sha, vec) VALUES (?,?,?,?) ON CONFLICT(rid) DO UPDATE "
                     "SET vec=excluded.vec, text_sha=excluded.text_sha",
                     (rid, embed.MODEL, text_sha(text_for(c)), embed.to_blob(v)))
        ix.add(rid, v)
        _event(conn, fid, "created", detail)
        counts[act] += 1
    db.bump_generation(conn)
    return counts


def max_rid(conn) -> int:
    return conn.execute("SELECT COALESCE(MAX(rid), 0) FROM facts").fetchone()[0]


def reconcile(conn: sqlite3.Connection, ix: VecIndex, cands: list[dict], src_header: str) -> dict:
    """Full path for one chunk's candidates. Thread-safe for the apply step."""
    if not cands:
        return {}
    vecs = embed.embed([text_for(c) for c in cands])
    with APPLY_LOCK:
        snap = max_rid(conn)
        neigh = [neighbors(conn, ix, c, v) for c, v in zip(cands, vecs)]
    decisions = decide(cands, neigh, src_header)
    with APPLY_LOCK:
        counts = apply(conn, ix, cands, vecs, decisions, snap)
        conn.commit()
    return counts
