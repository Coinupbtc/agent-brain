from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone

from . import config, db, redact

_DURABLE_RE = re.compile(
    r"\b(?:owner rule|owner,\s*202\d-|simplified technical english|\bste\b|obsidian|workstation|"
    r"7\.0\.0-1019|bambu lab h2c|metal44|dgx spark|ds41pico|connectx-7|always update obsidian)\b",
    re.I,
)
_ONE_OFF_RE = re.compile(r"^(?:on 202\d-|as of 202\d-|202\d-\d{2}-\d{2})", re.I)
_DURABLE_KINDS = ("preference", "decision", "lesson", "state")
_LOW_SCORE = 0.45


def _now() -> str:
    return db.now_utc()


def log_recall(conn, *, agent: str, q: str, mode: str, n_hits: int,
               top_score: float, ms: int) -> None:
    q_hash = hashlib.sha256((q or "").encode("utf-8")).hexdigest()[:12]
    preview = redact.redact(q or "")[0][:120]
    try:
        conn.execute(
            "INSERT INTO recall_log(ts, agent, q_hash, q_preview, mode, n_hits, top_score, ms)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (_now(), agent, q_hash, preview, mode, int(n_hits), float(top_score), int(ms)),
        )
        conn.commit()
    except sqlite3.Error:
        pass


def gap_report(conn, days: int = 7, write_page: bool = False) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN n_hits=0 THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN top_score < ? THEN 1 ELSE 0 END)"
        " FROM recall_log WHERE ts >= ?", (_LOW_SCORE, since)).fetchone()
    total, zero, low = (row[0] or 0), (row[1] or 0), (row[2] or 0)
    by_agent = {a: {"calls": c, "hits": h or 0, "avg_ms": round(m or 0.0, 1)} for a, c, h, m in conn.execute(
        "SELECT agent, COUNT(*), SUM(CASE WHEN n_hits>0 THEN 1 ELSE 0 END), AVG(ms)"
        " FROM recall_log WHERE ts >= ? GROUP BY agent ORDER BY 2 DESC", (since,))}
    top_zero = [{"q_preview": p, "n": n, "last_ts": lt, "max_score": round(ms or 0.0, 3)} for p, n, lt, ms in conn.execute(
        "SELECT q_preview, COUNT(*) n, MAX(ts), MAX(top_score) FROM recall_log WHERE ts >= ? AND n_hits=0"
        " GROUP BY q_preview ORDER BY n DESC, MAX(ts) DESC LIMIT 15", (since,))]
    active = conn.execute("SELECT COUNT(*) FROM facts WHERE status='active'").fetchone()[0]
    ever = conn.execute("SELECT COUNT(DISTINCT fact_id) FROM events WHERE event='recalled'").fetchone()[0]
    window = conn.execute(
        "SELECT COUNT(DISTINCT fact_id) FROM events WHERE event='recalled' AND ts >= ?", (since,)).fetchone()[0]
    pinned = conn.execute("SELECT COUNT(*) FROM facts WHERE status='active' AND pinned=1").fetchone()[0]
    report = {
        "days": days, "total_calls": total, "zero_hit_calls": zero,
        "low_score_calls": low,
        "hit_rate_pct": round(100.0 * (total - zero) / total, 1) if total else 0.0,
        "by_agent": by_agent, "top_zero_hits": top_zero,
        "active_facts": active, "ever_recalled_facts": ever,
        "recalled_window_facts": window, "pinned_facts": pinned,
    }
    if write_page:
        lines = [
            "---",
            'title: "Brain — Recall Gaps"',
            "tags: [brain, memory, gaps, generated]",
            f"updated: {db.today_local()}",
            "---",
            "",
            f"# Brain — Recall Gaps (last {days}d)",
            "",
            "> Hub: [[brain-index|Brain]]",
            "",
            f"- **Calls:** {total} · **Zero-hit:** {zero} · **Low-score (<0.45):** {low} · **Hit rate:** {report['hit_rate_pct']}%",
            f"- **Active facts:** {active} · **Ever recalled:** {ever} · **Recalled ({days}d):** {window} · **Pinned:** {pinned}",
            "",
            "## Top zero-hit queries",
            "",
        ]
        def _clean_md(s: str) -> str:
            return str(s).replace("`", "'").replace("|", "/").replace("\n", " ").strip()
        lines += [f"- ({z['n']}×, max={z['max_score']}) `{_clean_md(z['q_preview'])}`" for z in top_zero] or ["- (none)"]
        lines += ["", "## By agent", "", "| Agent | Calls | Hits | Avg ms |", "|---|---:|---:|---:|"]
        if by_agent:
            for a, st in by_agent.items():
                lines.append(f"| {_clean_md(a)} | {st['calls']} | {st['hits']} | {st['avg_ms']} |")
        else:
            lines.append("| (none) | 0 | 0 | 0 |")
        page = redact.redact("\n".join(lines) + "\n")[0]
        config.PAGES_DIR.mkdir(parents=True, exist_ok=True)
        tmp = config.PAGES_DIR / "brain-gaps.md.tmp"
        tmp.write_text(page, encoding="utf-8")
        tmp.replace(config.PAGES_DIR / "brain-gaps.md")
    return report


def curate_pins(conn, target_max: int = 40, dry_run: bool = False) -> dict:
    already = conn.execute("SELECT COUNT(*) FROM facts WHERE status='active' AND pinned=1").fetchone()[0]
    if already >= target_max:
        return {"already_pinned": already, "newly_pinned": 0, "total_pinned": already,
                "dry_run": dry_run, "sample": []}
    budget = target_max - already
    kinds = ",".join("?" * len(_DURABLE_KINDS))
    rows = conn.execute(
        f"SELECT id, topic, subject, statement, kind, confidence, n_sources, last_seen FROM facts"
        f" WHERE status='active' AND pinned=0 AND (valid_to IS NULL OR valid_to='') AND confidence >= 0.85"
        f" AND kind IN ({kinds}) AND n_sources >= 2"
        f" ORDER BY n_sources DESC, confidence DESC, last_seen DESC",
        _DURABLE_KINDS).fetchall()
    picked = []
    seen_subjects = set()
    for fid, topic, subj, stmt, kind, conf, nsrc, last_seen in rows:
        low = (stmt or "").lower()
        if _ONE_OFF_RE.match(low) or any(w in low for w in ("bug", "crash", "failed", "fixed on", "error")):
            continue
        if not _DURABLE_RE.search(stmt or ""):
            continue
        sk = (subj or "").strip().lower()
        if sk in seen_subjects:
            continue
        seen_subjects.add(sk)
        picked.append((fid, topic, subj, stmt, kind, conf, nsrc, last_seen))
        if len(picked) >= budget:
            break
    if not dry_run and picked:
        ts = _now()
        for fid, topic, subj, stmt, kind, conf, nsrc, last_seen in picked:
            conn.execute("UPDATE facts SET pinned=1, updated_at=? WHERE id=?", (ts, fid))
            conn.execute(
                "INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                (fid, ts, "pinned_curated",
                 json.dumps({"rule": "durable_invariant", "confidence": conf, "n_sources": nsrc})))
        db.bump_generation(conn)
        conn.commit()
    return {
        "already_pinned": already, "newly_pinned": len(picked),
        "total_pinned": already + len(picked), "dry_run": dry_run,
        "sample": [{"id": p[0], "topic": p[1], "subject": p[2], "kind": p[4], "n_sources": p[6],
                    "text": redact.redact(p[3])[0][:100]}
                   for p in picked[:12]],
    }