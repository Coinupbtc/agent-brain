"""Recall: hybrid search over facts with time, strength and history + exact-words episode search."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import date, timedelta

from . import config, db, embed, memory
from .index import VecIndex

STOP = set("""a an the and or but if then than so of to in on at by for from with about as is are was were be been
being do does did done have has had i me my mine we our us you your it its this that these those what which who whom
whose when where why how can could should would will shall may might must not no yes ok okay please tell know
remember recall any some all use used using get got there their they them he she his her just also still now new
like want need make made thing things one ones""".split())
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_HISTORY = re.compile(r"\b(used to|before|previously|originally|back (?:then|when|in)|at the time|history|timeline|"
                      r"changed?|switch(?:ed)?|when (?:did|was|were)|what happened|over time|evolution|was it|were we)\b", re.I)
_RESEARCH_Q = re.compile(r"\b(research|paper|arxiv|thesis|theses|news|trend|frontier|huggingface|hf|breakthrough|study|benchmark)\b", re.I)
_ARCHIVED_Q = re.compile(r"\b(archived[- ]?project|retired[- ]?lab)\b", re.I)
_RESEARCH_TRACKERS = ("/wiki/new-ai.md", "/wiki/crypto-opportunities.md", "/wiki/research/connections.md",
                      "/wiki/opportunity-intelligence-tracker.md", "/wiki/research/actions-pending.md")


def parse_when(q: str) -> tuple[str | None, bool]:
    """(date the question is about, wants history)."""
    ql = q.lower()
    history = bool(_HISTORY.search(ql))
    today = date.fromisoformat(db.today_local())
    m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", q)
    if m:
        return m.group(1), history
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b"
                  r"(?:,?\s*(20\d{2}))?", ql)
    if m:
        y = int(m.group(3)) if m.group(3) else today.year
        try:
            d = date(y, _MONTHS[m.group(1)], int(m.group(2)))
            if not m.group(3) and d > today:
                d = date(y - 1, d.month, d.day)
            return d.isoformat(), history
        except ValueError:
            pass
    m = re.search(r"\b(\d+)\s+(day|week|month)s?\s+ago\b", ql)
    if m:
        n = int(m.group(1)) * {"day": 1, "week": 7, "month": 30}[m.group(2)]
        return (today - timedelta(days=n)).isoformat(), True
    for word, n in (("yesterday", 1), ("last week", 7), ("last month", 30)):
        if word in ql:
            return (today - timedelta(days=n)).isoformat(), True
    m = re.search(r"\b(?:in|during|back in) (january|february|march|april|may|june|july|august|september|october|"
                  r"november|december)\b(?:\s+(20\d{2}))?", ql)
    if m:
        mo = _MONTHS[m.group(1)[:3]]
        y = int(m.group(2)) if m.group(2) else (today.year if mo <= today.month else today.year - 1)
        return date(y, mo, 15).isoformat(), True
    return None, history


def _query_tokens(q: str) -> list[str]:
    toks = []
    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*", q):
        t = t.strip("._-")
        if len(t) > 1 and t.lower() not in STOP and t.lower() not in toks:
            toks.append(t.lower())
    return toks[:14]


def _fts_query(q: str) -> str:
    return " OR ".join('"' + t + '"' for t in _query_tokens(q))


def _eff_from(f) -> str:
    return (f["valid_from"] or "")[:10] or db.local_date(f["first_seen"])


_SNAPSHOT = re.compile(r"^\s*(?:on|as of)\s+20\d{2}-\d{2}-\d{2}\b", re.I)
# "what serves chat right now": the asker wants the present state, not the dated snapshots around it
_NOW_Q = re.compile(r"\b(right now|currently|at the moment|these days|nowadays|now|today|still|current|live)\b", re.I)
FRESH_DAYS = 14


def _valid_at(f, at: str) -> bool:
    """True on `at`: states/plans until replaced; lessons/preferences once learned; events and decisions only
    if they happened in the two weeks up to `at` (a July event isn't 'what was true' on Oct 31)."""
    start = _eff_from(f)
    if start > at or (f["valid_to"] and f["valid_to"] <= at):
        return False
    if f["relation"] == "outdated" and db.local_date(f["last_seen"]) < at:
        return False  # found outdated with no known end date: only vouch for it up to its last confirmation
    # events, decisions, and dated snapshots ("On 2026-07-19 X was up", "As of 2026-07-12 …") are points in time
    if f["kind"] in ("event", "decision") or _SNAPSHOT.match(f["statement"] or ""):
        return start >= (date.fromisoformat(at) - timedelta(days=14)).isoformat()
    return True


def _chain_end(conn, f):
    seen = set()
    while f["superseded_by"] and f["id"] not in seen:
        seen.add(f["id"])
        nxt = conn.execute("SELECT * FROM facts WHERE id = ?", (f["superseded_by"],)).fetchone()
        if nxt is None:
            break
        f = nxt
    return f


def _before(conn, f, n: int = 2) -> list[dict]:
    out, cur, seen = [], f, {f["id"]}
    for _ in range(n):
        prev = conn.execute("SELECT * FROM facts WHERE superseded_by = ? AND relation IN ('changed', 'corrected') "
                            "ORDER BY COALESCE(valid_from, substr(first_seen,1,10)) DESC LIMIT 1",
                            (cur["id"],)).fetchone()
        if prev is None or prev["id"] in seen:
            break
        seen.add(prev["id"])
        out.append({"id": prev["id"], "statement": prev["statement"], "from": _eff_from(prev),
                    "to": prev["valid_to"] or "", "relation": prev["relation"]})
        cur = prev
    return out


def _item(conn, f, score: float, why_mode: bool, rel_score: float | None = None) -> dict:
    it = {k: f[k] for k in ("id", "topic", "subject", "statement", "status", "kind", "why", "valid_to",
                            "n_sources", "confidence", "superseded_by", "relation", "origin", "pinned")}
    it["since"] = _eff_from(f)
    it["first_seen"] = db.local_date(f["first_seen"])
    it["last_seen"] = db.local_date(f["last_seen"])
    it["score"] = round(score, 4)
    if rel_score is not None:
        it["rel"] = round(rel_score, 4)
    it["before"] = _before(conn, f) if f["status"] in ("active", "disputed", "dormant") else []
    if f["status"] == "disputed":
        ev = conn.execute("SELECT detail FROM events WHERE fact_id = ? AND event = 'disputed' ORDER BY id DESC LIMIT 1",
                          (f["id"],)).fetchone()
        it["disputed_with"] = ev[0] if ev else ""
    if why_mode:
        it["evidence"] = [dict(r) for r in conn.execute(
            "SELECT source_ref, ts, quote, role FROM evidence WHERE fact_id = ? ORDER BY ts DESC LIMIT 3", (f["id"],))]
    return it


def _spreading_activation(conn, seed_items: list[dict], used: set[str], mode: str,
                          max_extra: int = 2) -> list[dict]:
    """Two-hop associative expansion: entity/link bridge (hop 1) then cross-topic bridge (hop 2)."""
    if mode == "history" or not seed_items:
        return []
    seed_subjs = {(it.get("subject") or "").strip().lower() for it in seed_items[:5]}
    seed_subjs.discard("")
    seed_ids = {it.get("id") for it in seed_items[:5] if it.get("id")}
    seed_topics = {it.get("topic") for it in seed_items[:3] if it.get("topic")}
    if not seed_subjs:
        return []
    best_score = max((float(it.get("score") or 0.0) for it in seed_items), default=0.5)

    # Hop 1: canonical entity names matching seed subjects (via entities.name or entity_aliases.alias)
    canon_names: set[str] = set()
    try:
        sph = ",".join("?" * len(seed_subjs))
        for r in conn.execute(
            f"SELECT DISTINCT lower(e.name) AS nm FROM entities e WHERE lower(e.name) IN ({sph})",
            tuple(seed_subjs),
        ):
            if r["nm"]:
                canon_names.add(r["nm"])
        for r in conn.execute(
            f"SELECT DISTINCT lower(e.name) AS nm FROM entity_aliases a JOIN entities e ON e.id = a.entity_id "
            f"WHERE lower(a.alias) IN ({sph})",
            tuple(seed_subjs),
        ):
            if r["nm"]:
                canon_names.add(r["nm"])
    except sqlite3.OperationalError:
        canon_names = set()

    hop1_rows: list = []
    seen_h1: set[str] = set()
    try:
        if canon_names:
            cph = ",".join("?" * len(canon_names))
            for r in conn.execute(
                f"SELECT * FROM facts WHERE status IN ('active', 'dormant') AND lower(subject) IN ({cph}) "
                f"ORDER BY COALESCE(activation, 0) DESC LIMIT 12",
                tuple(canon_names),
            ):
                if r["id"] not in seen_h1:
                    seen_h1.add(r["id"])
                    hop1_rows.append(r)
        if seed_ids:
            iph = ",".join("?" * len(seed_ids))
            for r in conn.execute(
                f"SELECT f.* FROM links l JOIN facts f ON f.id = CASE WHEN l.a IN ({iph}) THEN l.b ELSE l.a END "
                f"WHERE (l.a IN ({iph}) OR l.b IN ({iph})) "
                f"AND COALESCE(l.status, 'open') IN ('open', 'accepted') "
                f"AND f.status IN ('active', 'dormant') LIMIT 12",
                (*seed_ids, *seed_ids, *seed_ids),
            ):
                if r["id"] not in seen_h1:
                    seen_h1.add(r["id"])
                    hop1_rows.append(r)
    except sqlite3.OperationalError:
        pass

    candidates: list[tuple[float, dict, str]] = []
    hop1_ids: list[str] = []
    for nf in hop1_rows:
        if nf["id"] in used:
            continue
        if any(_is_redundant(nf["statement"], ex["statement"]) for ex in seed_items):
            continue
        hop_score = best_score * 0.76 * (0.75 + 0.25 * nf["confidence"]) * memory.strength_factor(nf["activation"])
        candidates.append((hop_score, nf, "hop1:entity"))
        hop1_ids.append(nf["id"])
        if len(hop1_ids) >= 6:
            break

    # Hop 2: cross-topic associative bridge from hop-1 facts
    hop2_rows: list = []
    seen_h2: set[str] = set()
    if hop1_ids:
        try:
            hph = ",".join("?" * len(hop1_ids))
            for r in conn.execute(
                f"SELECT f.* FROM links l JOIN facts f ON f.id = CASE WHEN l.a IN ({hph}) THEN l.b ELSE l.a END "
                f"WHERE (l.a IN ({hph}) OR l.b IN ({hph})) "
                f"AND COALESCE(l.status, 'open') IN ('open', 'accepted') "
                f"AND f.status IN ('active', 'dormant') LIMIT 12",
                (*hop1_ids, *hop1_ids, *hop1_ids),
            ):
                if r["id"] not in seen_h2 and r["id"] not in seen_h1:
                    seen_h2.add(r["id"])
                    hop2_rows.append(r)
            if canon_names:
                cph = ",".join("?" * len(canon_names))
                for r in conn.execute(
                    f"SELECT * FROM facts WHERE status IN ('active', 'dormant') AND lower(subject) IN ({cph}) "
                    f"ORDER BY COALESCE(activation, 0) DESC LIMIT 12",
                    tuple(canon_names),
                ):
                    if r["id"] not in seen_h2 and r["id"] not in seen_h1:
                        seen_h2.add(r["id"])
                        hop2_rows.append(r)
        except sqlite3.OperationalError:
            pass

    for nf in hop2_rows:
        if nf["id"] in used:
            continue
        if nf.get("topic") in seed_topics:
            continue
        if any(_is_redundant(nf["statement"], ex["statement"]) for ex in seed_items):
            continue
        hop_score = best_score * 0.58 * (0.75 + 0.25 * nf["confidence"]) * memory.strength_factor(nf["activation"])
        candidates.append((hop_score, nf, "hop2:assoc"))

    candidates.sort(key=lambda x: -x[0])
    out: list[dict] = []
    for hop_score, nf, via in candidates:
        if nf["id"] in used:
            continue
        if any(_is_redundant(nf["statement"], ex["statement"]) for ex in out):
            continue
        used.add(nf["id"])
        it = _item(conn, nf, hop_score, mode == "why", rel_score=hop_score)
        it["via_spread"] = via
        out.append(it)
        if len(out) >= max_extra:
            break
    return out


def query(q: str, k: int = 8, at: str | None = None, mode: str = "recall", touch: bool = True,
          deep: bool = False, conn: sqlite3.Connection | None = None, ix: VecIndex | None = None,
          rerank: bool = True, embed_timeout: float = 2.0, rerank_pool: int = 30) -> dict:
    own = conn is None
    conn = conn or db.open_db()
    auto_at, history = parse_when(q)
    at = at or auto_at
    if mode == "recall" and re.match(r"\s*why\b", q, re.I):
        mode = "why"
    if mode == "recall" and history:
        mode = "history"
    statuses = ["active", "disputed", "superseded"] + (["dormant", "retired"] if deep else ["dormant"])
    ph = ",".join("?" * len(statuses))

    # lexical
    lex: list[int] = []
    fq = _fts_query(q)
    if fq:
        try:
            lex = [r[0] for r in conn.execute(
                f"SELECT f.rid FROM facts_fts JOIN facts f ON f.rid = facts_fts.rowid WHERE facts_fts MATCH ? "
                f"AND f.status IN ({ph}) ORDER BY bm25(facts_fts, 2.0, 1.0, 0.5) LIMIT 60", (fq, *statuses))]
        except sqlite3.OperationalError:
            lex = []
    # fresh lane (now-questions only): newest active state/plan facts of the last 14 days, ranked by BM25 and
    # requiring >=2 matching query stems (or an exact numeric/port/code token + 1 match) so a single common verb
    # ("served") cannot pull unrelated recent URLs ahead of the real answer (2026-11-28 audit).
    fresh: list[int] = []
    q_toks = _query_tokens(q)
    if fq and mode == "recall" and not at:
        try:
            cand_fresh = conn.execute(
                "SELECT f.rid, f.subject, f.statement FROM facts_fts JOIN facts f ON f.rid = facts_fts.rowid "
                "WHERE facts_fts MATCH ? AND f.status IN ('active', 'disputed') AND f.kind IN ('state', 'plan') "
                "AND f.first_seen > strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) "
                "ORDER BY bm25(facts_fts, 2.0, 1.0, 0.5) LIMIT 60", (fq, f"-{FRESH_DAYS} days")).fetchall()
            need = 2 if len(q_toks) >= 2 else 1
            for r in cand_fresh:
                hay = f"{r['subject']} {r['statement']}".lower()
                hits = 0
                for t in q_toks:
                    stem = t[:4] if len(t) >= 5 and t.isalpha() else t
                    if t in hay or (len(stem) >= 4 and stem in hay):
                        hits += 1
                if hits >= need:
                    fresh.append(r["rid"])
                    if len(fresh) >= 25:
                        break
        except sqlite3.OperationalError:
            fresh = []
    # semantic
    sem: list[int] = []
    sem_ok = False
    try:
        qv = embed.embed_query(q, timeout=embed_timeout)
        ix = ix if ix is not None else VecIndex.load(conn)
        sem = [rid for rid, _ in ix.search(qv, k=120)]
        sem_ok = True
    except Exception:  # noqa: BLE001 — lexical still answers
        pass
    rrf: dict[int, float] = {}
    for lst, wt in ((lex, 1.0), (sem, 1.0), (fresh, 1.6)):
        for rank, rid in enumerate(lst):
            rrf[rid] = rrf.get(rid, 0.0) + wt / (60 + rank)
    if not rrf:
        return {"q": q, "mode": mode, "at": at, "facts": [], "semantic": sem_ok}
    rows = {r["rid"]: r for r in conn.execute(
        f"SELECT * FROM facts WHERE rid IN ({','.join('?' * len(rrf))}) AND status IN ({ph})", (*rrf, *statuses))}
    history_q = mode in ("history", "why") or history or bool(at)
    pool = sorted((rid for rid in rrf if rid in rows), key=lambda r: -rrf[r])[: (60 if history_q else 45)]
    top = max(rrf[r] for r in pool) if pool else 1.0
    rel = {rid: rrf[rid] / top for rid in pool}
    reranked = False
    if rerank and pool:
        try:
            n = max(4, min(max(rerank_pool, 36) if history_q else rerank_pool, 40))
            def _rerank_doc(row) -> str:
                base = f"{row['subject']}: {row['statement']}"
                why = (row["why"] or "").strip()
                return f"{base} (why: {why})" if why else base
            xs = embed.rerank(q, [_rerank_doc(rows[r]) for r in pool[:n]])
            for rid, x in zip(pool[:n], xs):
                rel[rid] = 0.4 * rel[rid] + 0.6 / (1.0 + math.exp(-x))
            for rid in pool[n:]:
                rel[rid] *= 0.4
            reranked = True
        except Exception:  # noqa: BLE001
            pass
    scored = []
    now_q = mode == "recall" and not at and bool(_NOW_Q.search(q))
    wants_research = bool(_RESEARCH_Q.search(q))
    wants_archived = bool(_ARCHIVED_Q.search(q))
    today_d = date.fromisoformat(db.today_local())
    fresh_since = (today_d - timedelta(days=FRESH_DAYS)).isoformat()
    for rid in pool:
        f = rows[rid]
        w = config.STATUS_WEIGHT.get(f["status"], 0.5)
        if f["status"] == "superseded" and history_q:
            w = 0.98
        if f["status"] == "dormant":
            # 2026-12-14 audit: temporal/why lookups ask about the past; flatten status+ACT-R age penalties so
            # exact historical events are not beaten by newer tangential active facts (tw/when 71.0% -> recovery).
            w = 0.98 if history_q else 0.78
        if f["status"] == "retired":
            w = 0.3
        if at:
            w *= 1.3 if _valid_at(f, at) else 0.45
        if now_q:
            # a present-tense question: the current state leads; "On 2026-11-03 … was ds41" is context, not the answer
            is_snap = bool(_SNAPSHOT.match(f["statement"] or ""))
            if f["kind"] in ("event", "decision") or is_snap:
                try:
                    age = (today_d - date.fromisoformat(_eff_from(f)[:10])).days
                except ValueError:
                    age = 0
                if age > 14:
                    w *= 0.42 if is_snap else 0.55
                elif age > 2:
                    w *= 0.7
            elif f["kind"] in ("state", "plan") and f["status"] in ("active", "disputed"):
                # equally relevant current states: the one learned this fortnight is the likelier present truth
                w *= 1.25 if (f["first_seen"] or "") > fresh_since else 1.1
        if mode == "why" and (f["why"] or f["kind"] == "decision"):
            w *= 1.25
        if mode == "history" and f["kind"] in ("event", "decision"):
            w *= 1.06
        if not wants_archived and f["topic"] == "archived" and mode == "recall":
            w *= 0.75
        if not wants_research and f["topic"] == "research" and mode == "recall":
            w *= 0.85
        sf = memory.strength_factor(f["activation"])
        if history_q:
            sf = max(0.96, min(1.04, 0.96 + 0.08 * ((sf - 0.85) / 0.30)))
        s = rel[rid] * w * sf * (0.75 + 0.25 * f["confidence"])
        scored.append((s, rel[rid], f))
    scored.sort(key=lambda x: -x[0])
    if at:
        # "as of D": facts that weren't true yet (or were already over) don't answer; keep a few only if
        # nothing else is left
        valid = [x for x in scored if _valid_at(x[2], at)]
        scored = valid if len(valid) >= 3 else valid + [x for x in scored if not _valid_at(x[2], at)][: 3 - len(valid)]

    # replace stale facts by their current version unless the question is about the past
    out, used = [], set()
    for s, r_rel, f in scored:
        if f["status"] == "superseded" and not (history or at):
            cur = _chain_end(conn, f)
            if cur["id"] != f["id"] and cur["status"] in ("active", "disputed"):
                f = cur
        if f["id"] in used:
            continue
        used.add(f["id"])
        out.append(_item(conn, f, s, mode == "why", rel_score=r_rel))
        if len(out) >= k:
            break
    if mode == "history" and out:
        out = sorted(out, key=lambda it: it["since"])
    res = {"q": q, "mode": mode, "at": at, "facts": out, "semantic": sem_ok, "reranked": reranked}
    if mode == "recall" and not at:  # the gist of the one thing the answer is about, when there is one
        try:
            from . import digest
            dg = digest.for_recall(conn, out)
            if dg:
                res["digest"] = dg
        except Exception:  # noqa: BLE001 — a missing table or a busy DB never costs the answer
            pass
    # Surface relevant active dream links + 1-hop linked neighbor expansion (2026-12-14 upgrade)
    if out:
        try:
            fids = [it["id"] for it in out[:6]]
            lph = ",".join("?" * len(fids))
            lrows = conn.execute(
                f"SELECT id, a, b, relation, insight, so_what FROM links "
                f"WHERE (a IN ({lph}) OR b IN ({lph})) AND COALESCE(status, 'open') IN ('open', 'accepted') "
                f"ORDER BY created_at DESC LIMIT 2", (*fids, *fids)).fetchall()
            if lrows:
                res["links"] = [dict(r) for r in lrows]
                # 1-hop graph expansion (recall/why modes; skip out-of-order append in history mode)
                if mode != "history":
                    best_score = max((float(x.get("score") or 0.0) for x in out), default=0.5)
                    for lr in lrows:
                        other_id = lr["b"] if lr["a"] in used else lr["a"]
                        if other_id in used:
                            continue
                        nf = conn.execute(
                            "SELECT * FROM facts WHERE id = ? AND status IN ('active', 'dormant')", (other_id,)
                        ).fetchone()
                        if nf is not None:
                            used.add(nf["id"])
                            hop_score = round(best_score * 0.72, 4)
                            it_hop = _item(conn, nf, hop_score, mode == "why", rel_score=hop_score)
                            it_hop["via_link"] = lr["relation"] or "link"
                            out.append(it_hop)
                            break
        except sqlite3.OperationalError:
            pass
    # Spreading activation: entity/link bridge (hop 1) + cross-topic associative bridge (hop 2)
    if out and mode != "history":
        try:
            extra = _spreading_activation(conn, out, used, mode, max_extra=2)
            if extra:
                out.extend(extra)
        except sqlite3.OperationalError:
            pass
    # Adaptive zero-hit fallback: relaxed OR FTS across active facts when nothing matched
    if not out and mode == "recall" and not at and len(_query_tokens(q)) >= 2:
        try:
            relaxed = " OR ".join(_query_tokens(q)[:6])
            fb_rows = conn.execute(
                "SELECT f.* FROM facts_fts JOIN facts f ON f.rid = facts_fts.rowid "
                "WHERE facts_fts MATCH ? AND f.status = 'active' "
                "ORDER BY bm25(facts_fts, 2.0, 1.0, 0.5) LIMIT 3", (relaxed,)).fetchall()
            for nf in fb_rows:
                if nf["id"] in used:
                    continue
                used.add(nf["id"])
                out.append(_item(conn, nf, 0.46, False, rel_score=0.46))
        except sqlite3.OperationalError:
            pass
    if mode in ("why", "history") or len(out) < 3:
        res["episodes"] = search_episodes(q, k=3, conn=conn)
    if touch and out:
        _touch(conn, [it["id"] for it in out[: min(k, 6)]],
               detail={"agent": "cli", "top_score": round(float(out[0].get("score") or 0.0), 3)})
    if own:
        conn.close()
    return res


def hot_subjects(days: int = 7, n: int = 12, conn=None) -> list[dict]:
    """What the owner's life is about right now: subjects mentioned in sources of the last `days` days (by
    source time, so backfilled July chats don't count), owner's own words weighted double, recalls counted."""
    own = conn is None
    conn = conn or db.open_db(readonly=True)
    since = f"-{int(days)} days"
    rows = conn.execute(
        """SELECT f.subject, f.topic, COUNT(DISTINCT f.id) AS facts,
                  SUM(CASE WHEN e.role = 'user' THEN 2 ELSE 1 END) AS weight, MAX(e.ts) AS last
           FROM evidence e JOIN facts f ON f.id = e.fact_id
           WHERE e.ts >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) AND f.status IN ('active', 'disputed')
             AND f.topic <> 'other'
           GROUP BY f.subject ORDER BY weight DESC, last DESC LIMIT ?""", (since, n * 3)).fetchall()
    recalled = dict(conn.execute(
        """SELECT f.subject, COUNT(*) FROM events ev JOIN facts f ON f.id = ev.fact_id
           WHERE ev.event = 'recalled' AND ev.ts >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?) GROUP BY f.subject""",
        (since,)).fetchall())
    out = []
    for r in rows:
        latest = [x[0] for x in conn.execute(
            """SELECT statement FROM facts WHERE subject = ? AND status IN ('active', 'disputed')
               ORDER BY last_seen DESC LIMIT 2""", (r["subject"],))]
        out.append({"subject": r["subject"], "topic": r["topic"], "facts": r["facts"],
                    "score": int(r["weight"]) + 2 * recalled.get(r["subject"], 0),
                    "last": db.local_date(r["last"]), "latest": latest})
    out.sort(key=lambda x: (-x["score"], x["last"]))
    if own:
        conn.close()
    return out[:n]


def _touch(conn, ids: list[str], detail: dict | str | None = None) -> None:
    """Remembering strengthens memory: log a recall event with telemetry detail for what was surfaced."""
    try:
        now = db.now_utc()
        det = "" if detail is None else (detail if isinstance(detail, str) else json.dumps(detail, separators=(",", ":")))
        conn.executemany("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,'recalled',?)",
                         [(i, now, det) for i in ids])
        conn.commit()
    except sqlite3.OperationalError:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass  # read-only or busy: recall must never fail (or wait) on bookkeeping


def timeline(subject_q: str, conn=None, k: int = 30) -> list[dict]:
    """Every version of the best-matching thing, oldest first: same subject + the whole replace chain."""
    own = conn is None
    conn = conn or db.open_db()
    res = query(subject_q, k=3, mode="recall", touch=False, conn=conn, rerank=True)
    if not res["facts"]:
        return []
    top = conn.execute("SELECT * FROM facts WHERE id = ?", (res["facts"][0]["id"],)).fetchone()
    ids: set[str] = set()
    frontier = [top["id"]]
    while frontier and len(ids) < 200:  # walk replacements both ways (subjects get renamed across sources)
        fid = frontier.pop()
        ids.add(fid)
        f = conn.execute("SELECT superseded_by FROM facts WHERE id = ?", (fid,)).fetchone()
        nxt = [f["superseded_by"]] if f and f["superseded_by"] else []
        prev = [r[0] for r in conn.execute("SELECT id FROM facts WHERE superseded_by = ? AND relation IN "
                                           "('changed', 'corrected', 'refined')", (fid,))]
        frontier += [x for x in nxt + prev if x not in ids]
    if len(ids) == 1:  # nothing ever replaced it: show every version of the same subject instead
        ids |= {r["id"] for r in conn.execute(
            "SELECT id FROM facts WHERE lower(subject) = lower(?) AND status <> 'retired'", (top["subject"],))}
    rows = conn.execute(f"SELECT * FROM facts WHERE id IN ({','.join('?' * len(ids))}) AND status <> 'retired'",
                        tuple(ids)).fetchall()
    rows = sorted(rows, key=lambda r: (_eff_from(r), r["first_seen"]))[-k:]
    out = [_item(conn, r, 0.0, False) for r in rows]
    for it in out:
        it["timeline_of"] = top["subject"]
    if own:
        conn.close()
    return out


def search_episodes(q: str, k: int = 8, since: str | None = None, role: str | None = None,
                    conn=None) -> list[dict]:
    own = conn is None
    conn = conn or db.open_db(readonly=True)
    fq = _fts_query(q)
    if not fq:
        return []
    sql = ("SELECT t.episode_id, t.seq, t.ts, t.role, e.source, e.title, "
           "snippet(turns_fts, 0, '«', '»', '…', 28) AS snip FROM turns_fts "
           "JOIN turns t ON t.id = turns_fts.rowid JOIN episodes e ON e.id = t.episode_id "
           "WHERE turns_fts MATCH ?")
    args: list = [fq]
    if since:
        sql += " AND t.ts >= ?"
        args.append(db.norm_ts(since))
    if role:
        sql += " AND t.role = ?"
        args.append(role)
    sql += " ORDER BY bm25(turns_fts) LIMIT ?"
    args.append(k)
    try:
        rows = conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        rows = []
    out = [{"when": db.local_stamp(r["ts"]), "source": r["source"], "title": r["title"],
            "who": "you" if r["role"] == "user" else "AI", "snippet": " ".join(r["snip"].split()),
            "episode": r["episode_id"], "seq": r["seq"]} for r in rows]
    if own:
        conn.close()
    return out


# ---- rendering ---------------------------------------------------------------------------------
def _short(s: str, width: int) -> str:
    return s if not width or len(s) <= width else s[: width - 1].rstrip() + "…"


def _is_redundant(extra: str, base: str, thresh: float = 0.78) -> bool:
    """True when `extra` adds almost no new content words beyond `base` (avoids burning tight hook budgets)."""
    ew = {w for w in re.findall(r"[a-z0-9]{3,}", (extra or "").lower())}
    if not ew:
        return True
    bw = {w for w in re.findall(r"[a-z0-9]{3,}", (base or "").lower())}
    return (len(ew & bw) / len(ew)) >= thresh


def render(res: dict, width: int = 260, max_chars: int = 0, header: bool = True) -> str:
    head_lines: list[str] = []
    if header:
        t = {"recall": "What I remember", "why": "Why (with the words it came from)",
             "history": "How it changed (oldest first)", "when": "Timeline"}.get(res["mode"], "Memory")
        if res.get("at"):
            t += f" — as of {res['at']}"
        head_lines.append(f"🧠 {t}:")
    listed = {it["id"] for it in res["facts"]}
    dg = res.get("digest") or None
    if dg:
        head_lines.append(f"◆ {dg['subject']} — the gist as of {dg['as_of']} ({dg['n_facts']} facts): {dg['text']}")

    # Pass 1: build every fact's core block (bullet + non-redundant why) so tight max_chars budgets
    # never chop Facts #3-#6 off just because Fact #1 had verbose verbatim quotes (2026-11-28 upgrade).
    shown_of_subject = 0
    fact_entries: list[tuple[dict, list[str]]] = []
    facts_iter = res["facts"]
    if max_chars and res["mode"] == "history":
        # Pack highest-relevance facts first so tight hook budgets never drop the top answer under oldest-first sort.
        facts_iter = sorted(res["facts"], key=lambda it: -float(it.get("score") or 0.0))
    head_chars = sum(len(ln) + 1 for ln in head_lines)
    kept_chars = head_chars
    for it in facts_iter:
        if dg and (it.get("subject") or "").strip().lower() == dg["subject"].strip().lower():
            shown_of_subject += 1
            if shown_of_subject > 3:
                continue  # the gist covers the rest; keep the three freshest specifics (ids, dates)
        tag = {"disputed": "⚠ disputed · ", "dormant": "faded · ", "superseded": "", "retired": "retired · "}.get(
            it["status"], "")
        if it["status"] == "superseded":
            span = f"{it['since']} → {it['valid_to'] or '?'}"
            tag = "was · "
        else:
            span = f"since {it['since']}"
        src = f"{it['n_sources']} source{'s' if it['n_sources'] != 1 else ''}"
        core = [f"• [{it['topic']}] {_short(it['statement'], width)} — {tag}{span} · {src} · {it['id']}"]
        why_txt = (it.get("why") or "").strip()
        if why_txt and res["mode"] in ("why", "recall"):
            if not max_chars or not _is_redundant(why_txt, it["statement"]):
                core.append(f"    ↳ why: {_short(why_txt, 180 if max_chars else 220)}")
        c_len = sum(len(ln) + 1 for ln in core)
        if max_chars and res["mode"] == "history" and fact_entries and kept_chars + c_len > max_chars - 12:
            continue
        fact_entries.append((it, core))
        kept_chars += c_len
    if max_chars and res["mode"] == "history":
        fact_entries.sort(key=lambda pair: pair[0].get("since") or "")

    core_chars = sum(len(ln) + 1 for ln in head_lines) + sum(
        len(ln) + 1 for _, core in fact_entries for ln in core
    )
    extra_budget = (max_chars - core_chars - 12) if max_chars else 10**9

    # Pass 2: assemble in-place, spending only remaining budget on before/evidence/links/episodes.
    lines = list(head_lines)
    for it, core in fact_entries:
        lines.extend(core)
        for b in it.get("before") or []:
            if b["id"] in listed:
                continue  # already shown as its own line (history mode)
            ln = f"    ⟲ before: {_short(b['statement'], 140 if max_chars else 160)} ({b['from']} → {b['to'] or '?'})"
            if len(ln) + 1 <= extra_budget:
                lines.append(ln)
                extra_budget -= len(ln) + 1
        evs = it.get("evidence") or []
        if max_chars:
            # Under tight hook/eval caps, attach at most 1 non-redundant short quote per fact when budget allows.
            evs = [ev for ev in evs if not _is_redundant(ev.get("quote") or "", it["statement"] + " " + (it.get("why") or ""))][:1]
        for ev in evs:
            who = {"user": "you", "assistant": "AI", "note": "note"}.get(ev["role"] or "", ev["role"] or "")
            q_w = 140 if max_chars else 200
            ln = (f"    “{_short(ev['quote'], q_w)}” — {who}, {_src_label(ev['source_ref'])}"
                  f"{', ' + db.local_date(ev['ts']) if ev['ts'] else ''}")
            if len(ln) + 1 <= extra_budget:
                lines.append(ln)
                extra_budget -= len(ln) + 1
    for lk in res.get("links") or []:
        ln = f"  ⚡ link ({lk.get('relation') or 'note'}): {_short(lk.get('insight') or '', 180 if max_chars else 200)}"
        if len(ln) + 1 <= extra_budget:
            lines.append(ln)
            extra_budget -= len(ln) + 1
    for e in res.get("episodes") or []:
        ln = f"  💬 {e['when']} · {e['who']} ({e['source']}): {_short(e['snippet'], 180 if max_chars else 220)}"
        if len(ln) + 1 <= extra_budget:
            lines.append(ln)
            extra_budget -= len(ln) + 1
    if len(lines) == (1 if header else 0):
        lines.append("  (nothing remembered about that yet)")
    text = "\n".join(lines)
    if max_chars and len(text) > max_chars:
        cut = text[:max_chars].rsplit("\n", 1)[0]
        text = cut + "\n  …"
    return text


def _src_label(ref: str) -> str:
    if ref.startswith("/"):
        return ref.rsplit("/", 1)[-1]
    if ref.startswith("manual:"):
        return "told directly"
    return ref.split(":")[0] + " chat"


def show(fid: str) -> str:
    conn = db.open_db(readonly=True)
    f = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
    if f is None:
        return f"no fact {fid}"
    out = [f"{f['id']} [{f['topic']} · {f['kind']} · {f['status']}] {f['subject']}", f"  {f['statement']}"]
    if f["why"]:
        out.append(f"  why: {f['why']}")
    out.append(f"  valid {_eff_from(f)} → {f['valid_to'] or 'now'} · seen {db.local_date(f['first_seen'])}.."
               f"{db.local_date(f['last_seen'])} · {f['n_sources']} sources · confidence {f['confidence']:.2f}"
               f" · strength {f['activation'] if f['activation'] is not None else '-'} · origin {f['origin']}"
               f"{' · pinned' if f['pinned'] else ''}")
    if f["superseded_by"]:
        out.append(f"  replaced by {f['superseded_by']} ({f['relation']})")
    for b in _before(conn, f, n=5):
        out.append(f"  before: {b['statement']} ({b['from']} → {b['to']})")
    out.append("  evidence:")
    for r in conn.execute("SELECT * FROM evidence WHERE fact_id = ? ORDER BY ts", (fid,)):
        out.append(f"    - {db.local_date(r['ts']) if r['ts'] else '?'} {r['role']} {r['source_ref']}\n      “{r['quote']}”")
    out.append("  history:")
    for r in conn.execute("SELECT ts, event, detail FROM events WHERE fact_id = ? AND event <> 'recalled' ORDER BY id",
                          (fid,)):
        out.append(f"    - {db.local_stamp(r['ts'])} {r['event']} {r['detail'] or ''}"[:300])
    n = conn.execute("SELECT COUNT(*) FROM events WHERE fact_id = ? AND event = 'recalled'", (fid,)).fetchone()[0]
    out.append(f"  recalled {n}×")
    return "\n".join(out)