"""Daytime naps: the morning's conversations become facts by the afternoon.

The nightly sleep learns everything, but a decision made at 09:00 only became a *fact* the next morning
(same-day recall had only the exact-words episode search). A nap runs hourly while the engine is idle:
ingest, queue conversations that went quiet and changed tier-1 notes, consolidate a handful, embed.
Night-only work (backlog tiers 3-4, settle, reality, decay, digests, dreams, pages) stays in the sleep.

Polite by construction: it starts only when nobody is using the chat model (connections <= N, nobody
waiting), each item still yields while anyone is queued, and it stops at once when the model or the
embedder goes away. It never runs beside the sleep and always stops before 00:15.
"""
from __future__ import annotations

import fcntl
import json
import logging
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config, db, embed, llm  # noqa: F401

log = logging.getLogger("brain")


def _desired_mode() -> str | None:
    try:
        return json.loads((config.HOME / ".local/state/hermes/spark-stack.json").read_text()).get("desired")
    except Exception:  # noqa: BLE001
        return None


def _hard_deadline(minutes: float) -> float:
    """Now + minutes, but never past 00:15 local: the sleep starts at 00:30 and gets the night to itself."""
    tz = ZoneInfo(config.TZ)
    now = datetime.now(tz)
    cut = now.replace(hour=0, minute=15, second=0, microsecond=0)
    if cut <= now:
        cut += timedelta(days=1)
    return min(time.time() + minutes * 60, cut.timestamp())


def _sleep_running() -> bool:
    try:
        f = open(config.STATE / "sleep.lock", "w")
    except OSError:
        return False
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        f.close()


def run(max_items: int | None = None, workers: int | None = None, minutes: float | None = None,
        max_connections: int | None = None) -> dict:
    config.STATE.mkdir(parents=True, exist_ok=True)
    out: dict = {"started": db.now_utc()}
    lockf = open(config.STATE / "nap.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        out["skipped"] = "another nap is running"
        return _finish(out)
    try:
        if _sleep_running():
            out["skipped"] = "the sleep is running"
            return _finish(out)
        if _desired_mode() == "video":
            out["skipped"] = "spark-stack desired=video: no chat model"
            return _finish(out)
        if not llm.healthy():
            out["skipped"] = "chat model down"
            return _finish(out)
        ld = llm.load()
        if not llm.idle(max_connections if max_connections is not None else config.NAP_MAX_CONNECTIONS):
            out["skipped"] = f"engine in use (connections {ld['connections']}, waiting {ld['waiting']})"
            return _finish(out)
        if not embed.healthy(wait_s=20, start=True):
            out["skipped"] = "embedder (vault-cr-daemon) down"
            return _finish(out)
        from . import consolidate, index, sources
        hard_deadline = _hard_deadline(minutes or config.NAP_MINUTES)
        conn = db.open_db()
        out["ingest"] = sources.ingest_all(conn)["total"]
        out["scan"] = {"notes": sources.scan_notes(conn, max_tier=1), "episodes": sources.queue_episodes(conn)}
        pending = conn.execute("SELECT COUNT(*) FROM work WHERE status = 'pending' AND tier <= 1").fetchone()[0]
        out["fresh_pending"] = pending
        if pending:
            out["consolidate"] = consolidate.run(limit=max_items or config.NAP_ITEMS, workers=workers or config.NAP_WORKERS,
                                                 deadline=hard_deadline, tiers=(0, 1))
            out["embedded"] = index.ensure_vectors(conn)
            out["fresh_left"] = conn.execute(
                "SELECT COUNT(*) FROM work WHERE status = 'pending' AND tier <= 1").fetchone()[0]
            if (out["consolidate"].get("done") or 0) and not out["consolidate"].get("stopped"):
                from . import digest  # the gist of up to 3 subjects the new facts touched stays current the same day
                out["digest"] = digest.run(max_subjects=3, deadline=time.time() + 5 * 60)
        if not (out.get("consolidate") or {}).get("stopped"):
            from . import memory  # no model: today's recalls and new facts get their strength now, not at 05:30
            out["decay"] = memory.decay(conn)
            # Stack facts that keep winning recall are checked against CURRENT.md (live truth) a batch at a time, so a
            # "right now" answer stops quoting the old topology within hours, not after the oldest-first nightly sweep
            # reaches it. More when CURRENT.md itself was learned this nap.
            from . import settle
            tier0 = conn.execute("SELECT COUNT(*) FROM work WHERE tier = 0 AND status = 'done' AND done_at >= ?",
                                 (out["started"],)).fetchone()[0]
            out["reality"] = settle.reality_check(
                conn, max_facts=config.NAP_REALITY_TIER0 if tier0 else config.NAP_REALITY, deadline=time.time() + 6 * 60)
            _catch_up(conn, out, hard_deadline)
        return _finish(out)
    finally:
        lockf.close()


def _catch_up(conn, out: dict, hard_deadline: float) -> None:
    """Idle daytime engine = catch-up time (2026-11-19, owner: "more automatic"). In order, while the engine stays
    idle and the nap has time: a night step that failed (digest after a model outage), disputes for the court, then
    the settle backlog (cascade + late arrivals). Each model call still waits while anyone else uses the engine, and
    a step that finds the engine busy at its start is skipped (the next nap tries again)."""
    import json as _json
    from . import court, digest, settle
    try:
        last = _json.loads((config.STATE / "last-sleep.json").read_text())
    except (OSError, ValueError):
        last = {}
    failed = {e.split(":", 1)[0] for e in last.get("errors") or []}
    steps: list[tuple[str, object]] = []
    if "digest" in failed and not _redone(last, "digest"):
        steps.append(("digest_catch_up", lambda d: digest.run(max_subjects=config.DIGEST_MAX, deadline=d,
                                                                    workers=config.NAP_WORKERS)))
    steps.append(("court", lambda d: court.run(conn, max_pairs=config.NAP_COURT_PAIRS, deadline=d,
                                                workers=config.NAP_WORKERS)))
    steps.append(("settle", lambda d: settle.run(conn, deadline=d, workers=config.NAP_WORKERS,
                                                  late_max_calls=config.NAP_SETTLE_LATE_CALLS)))
    for name, fn in steps:
        left = hard_deadline - time.time()
        if left < 120:
            out.setdefault("catch_up_skipped", []).append(f"{name}: out of time")
            break
        if not llm.idle(config.NAP_MAX_CONNECTIONS):
            out.setdefault("catch_up_skipped", []).append(f"{name}: engine in use")
            break
        try:
            out[name] = fn(hard_deadline - 60)
            if name == "digest_catch_up":
                _mark_redone(last, "digest")
        except llm.LLMDown as e:
            out.setdefault("catch_up_skipped", []).append(f"{name}: model down ({e})")
            break


def _redone(last: dict, step: str) -> bool:
    return (last.get("redone") or {}).get(step) == last.get("started")


def _mark_redone(last: dict, step: str) -> None:
    """Record that a failed night step was redone by a nap, so later naps don't redo it again."""
    import json as _json
    p = config.STATE / "last-sleep.json"
    try:
        cur = _json.loads(p.read_text())
        if cur.get("started") != last.get("started"):
            return
        cur.setdefault("redone", {})[step] = cur.get("started")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(_json.dumps(cur, indent=1, default=str))
        tmp.replace(p)
    except (OSError, ValueError):
        pass


def _finish(out: dict) -> dict:
    out["ended"] = db.now_utc()
    c = out.get("consolidate") or {}
    out["ok"] = not c.get("stopped")
    try:
        conn = db.open_db()
        conn.execute("INSERT INTO runs(kind, started_at, ended_at, status, stats) VALUES ('nap', ?, ?, ?, ?)",
                     (out["started"], out["ended"], "ok" if out["ok"] else "error", json.dumps(out, default=str)))
        conn.commit()
    except Exception as e:  # noqa: BLE001 — bookkeeping never fails a nap
        log.warning("nap: could not record run: %s", e)
    tmp = config.STATE / "last-nap.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, default=str))
    tmp.replace(config.STATE / "last-nap.json")
    if out.get("skipped"):
        log.info("nap: skipped: %s", out["skipped"])
    else:
        log.info("nap: %s", json.dumps({k: v for k, v in out.items() if k in ("fresh_pending", "fresh_left", "embedded")}
                                       | {"done": c.get("done"), "retry": c.get("retry"), "stopped": c.get("stopped")}))
    return out
