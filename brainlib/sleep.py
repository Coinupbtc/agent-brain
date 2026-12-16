"""The nightly cycle — like sleep: the day's conversations become memory, the unused fades.

  1 ingest      copy new conversation turns (exact words, redacted)
  2 your edits  Obsidian page edits flow in first, so they win
  3 scan        queue changed notes + conversations that went quiet
  4 consolidate extract + reconcile until the deadline (2 model streams)
  5 vectors     embed anything new
  6 settle      cascade changes + late arrivals (parallel; leaves ~75 min for the steps below)
  7 reality     stack facts vs CURRENT.md
  8 decay       strength update; unused facts fade, mentioned ones revive
  9 court       disputed pairs judged with both sides' evidence (brainlib/court.py)
 10 digest      the gist of each subject whose facts changed (one dated paragraph, parallel)
 11 dream       at most two real connections
 12 settle_more the settle backlog until the deadline
 13 pages       rewrite the Obsidian pages
 14 snapshot    consistent copy for backups (keeps 3)
A failing step is recorded and the rest still run; any failure exits 1 so the wrapper pages.
"""
from __future__ import annotations

import fcntl
import json
import logging
import sqlite3
import time
import traceback
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import config, db

log = logging.getLogger("brain")
KEEP_SNAPSHOTS = 3


def _deadline(until: str, max_hours: float = 6.0) -> float:
    tz = ZoneInfo(config.TZ)
    hh, mm = (int(x) for x in until.split(":"))
    now = datetime.now(tz)
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if d <= now:
        d += timedelta(days=1)
    return min(d.timestamp(), time.time() + max_hours * 3600)


def snapshot() -> dict:
    config.SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    config.SNAPSHOTS.chmod(0o700)  # copies of every conversation: owner only
    dst_path = config.SNAPSHOTS / f"brain-{db.today_local()}.db"
    tmp = dst_path.with_suffix(".db.tmp")
    src = sqlite3.connect(str(config.DB_PATH))
    dst = sqlite3.connect(str(tmp))
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    tmp.replace(dst_path)
    dst_path.chmod(0o600)
    snaps = sorted(config.SNAPSHOTS.glob("brain-*.db"))
    for old in snaps[:-KEEP_SNAPSHOTS]:
        old.unlink()
    return {"file": dst_path.name, "mb": round(dst_path.stat().st_size / 1e6, 1), "kept": min(len(snaps), KEEP_SNAPSHOTS)}


def _desired_mode() -> str | None:
    try:
        return json.loads((config.HOME / ".local/state/hermes/spark-stack.json").read_text()).get("desired")
    except Exception:  # noqa: BLE001
        return None


def _wait_for_night_queue(max_min: int = 90) -> int:
    """The owner's night queue (career reviews) gets the model first; start once it is done."""
    import subprocess
    waited = 0
    while waited < max_min:
        r = subprocess.run(["systemctl", "--user", "is-active", "night-queue.service"], capture_output=True, text=True)
        if r.stdout.strip() not in ("active", "activating"):
            break
        time.sleep(60)
        waited += 1
    return waited


def write_brief(conn, report: dict) -> dict:
    """Morning brief for the Daily Gazette (Telegram): what the brain did overnight + what needs the owner."""
    def out(k: str) -> dict:
        return (report["steps"].get(k) or {}).get("out") or {}
    c = out("consolidate").get("facts", {})
    learned = int(sum(c.get(k, 0) for k in ("add", "update", "refine", "older", "conflict")))
    ct = out("court")
    settled = int(sum(ct.get(k, 0) for k in ("both_true", "a_replaced", "b_replaced", "a_wrong", "b_wrong")))
    changed = (int(c.get("update", 0)) + sum(int(out(k).get("retired", 0)) for k in ("settle", "reality", "settle_more"))
               + int(sum(ct.get(k, 0) for k in ("a_replaced", "b_replaced", "a_wrong", "b_wrong"))))
    d = out("decay")
    dreams = out("dream").get("made") or []
    # Needs You (2026-11-19): only what the court could NOT settle about the owner, people, career or money, with the
    # judge's lean — not every flagged pair (202 sat in the brief for weeks and none were ever settled by hand)
    from . import court  # noqa: PLC0415
    owner = court.owner_cases(conn, limit=5)
    brief = {"date": db.today_local(), "at": db.now_utc(), "learned": learned, "changed": changed,
             "faded": d.get("faded", 0), "revived": d.get("revived", 0), "settled_disputes": settled,
             "dreams": [{"insight": x["insight"], "so_what": x.get("so_what", "")} for x in dreams],
             "disputed_n": len(owner), "disputed": owner,
             "disputes_total": conn.execute("SELECT COUNT(*) FROM facts WHERE status = 'disputed'").fetchone()[0],
             "settle_waiting": out("settle_more").get("changes_waiting", out("settle").get("changes_waiting")),
             "backlog": conn.execute("SELECT COUNT(*) FROM work WHERE status = 'pending'").fetchone()[0]}
    tmp = config.STATE / "brief.json.tmp"
    tmp.write_text(json.dumps(brief, indent=1))
    tmp.replace(config.STATE / "brief.json")
    return {k: v for k, v in brief.items() if k not in ("disputed", "dreams")}


def run(until: str = "05:30", workers: int | None = None, max_items: int = 0) -> int:
    config.STATE.mkdir(parents=True, exist_ok=True)
    lockf = open(config.STATE / "sleep.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.warning("sleep: another sleep is running; exiting")
        print("another brain sleep is already running")
        return 0
    # everything the night needs is imported now (00:30): editing a module later in the night can't break this run
    from . import consolidate, court, digest, dream, entities, feeds, index, llm, loops, memory, pages, settle, sources, telemetry
    t0 = time.time()
    config.POLITE_OTHERS = config.SLEEP_POLITE_OTHERS   # at night yield only to real contention (see llm.busy)
    deadline = _deadline(until)
    conn = db.open_db()
    report: dict = {"started": db.now_utc(), "steps": {}, "errors": []}

    def step(name: str, fn):
        s = time.time()
        try:
            out = fn()
            report["steps"][name] = {"s": round(time.time() - s, 1), "out": out}
            log.info("sleep: %s ok in %.0fs: %s", name, time.time() - s, json.dumps(out, default=str)[:600])
        except Exception as e:  # noqa: BLE001 — record, keep going
            report["errors"].append(f"{name}: {type(e).__name__}: {e}")
            report["steps"][name] = {"s": round(time.time() - s, 1), "error": f"{type(e).__name__}: {e}"}
            log.error("sleep: %s failed: %s", name, traceback.format_exc()[-1500:])

    step("ingest", lambda: sources.ingest_all(conn)["total"])
    step("your_edits", lambda: pages.import_all(conn))
    step("feeds", lambda: feeds.sync_all(conn, git_days=7))
    step("scan", lambda: {"notes": sources.scan_notes(conn), "episodes": sources.queue_episodes(conn)})
    video = _desired_mode() == "video"  # the video setup leaves :8888 dark on purpose: no page
    up = (not video) and llm.healthy(wait_s=900)
    if up:
        report["waited_for_night_queue_min"] = _wait_for_night_queue()
    if up:
        step("consolidate", lambda: consolidate.run(limit=max_items, workers=workers or config.WORKERS,
                                                    deadline=deadline))
        stopped = ((report["steps"].get("consolidate") or {}).get("out") or {}).get("stopped")
        if stopped:  # the model or the embedder went away mid-run: page, the items stay pending
            report["errors"].append(f"consolidate: {stopped}")
    elif video:
        report["skipped"] = "spark-stack desired=video: no chat model; consolidation waits"
    else:
        report["errors"].append("consolidate: chat model on :8888 down for 15 min; skipped")
    step("vectors", lambda: {"embedded": index.ensure_vectors(conn)})
    late_budget = deadline + 40 * 60  # nothing may delay the morning brief (the Gazette builds at 06:35)
    if up:
        # Settle first, but never into the time the court / digest / dream need (2026-11-19: with a 1,084-change
        # backlog an open-ended settle would eat the night); whatever it leaves continues in settle_more and the naps.
        settle_cut = min(late_budget, max(time.time() + 20 * 60, deadline - 75 * 60))
        step("settle", lambda: settle.run(conn, deadline=settle_cut, workers=config.SETTLE_WORKERS))
        step("reality", lambda: settle.reality_check(conn, max_facts=config.REALITY_MAX, deadline=late_budget))
    step("decay", lambda: memory.decay(conn))
    step("maintain", lambda: {
        "subjects_merged": digest.merge_case_subjects(conn),
        "entities": entities.consolidate_subjects(conn, max_merges=100),
    })
    if up and time.time() < late_budget:
        step("court", lambda: court.run(conn, max_pairs=config.COURT_MAX, deadline=late_budget,
                                        workers=config.SETTLE_WORKERS))
    step("dispute_archive", lambda: court.archive_stale_non_owner(conn, older_than_days=30))
    step("loops", lambda: loops.sync_from_facts(conn))
    if up and time.time() < late_budget:
        step("digest", lambda: digest.run(max_subjects=config.DIGEST_MAX, deadline=deadline + 45 * 60,
                                          workers=config.SETTLE_WORKERS))
    if up and time.time() < deadline + 45 * 60:
        step("dream", lambda: dream.run(n=2))
    if up and time.time() < deadline - 5 * 60:
        step("settle_more", lambda: settle.run(conn, deadline=deadline, workers=config.SETTLE_WORKERS))
    step("pages", lambda: pages.run())
    step("brief", lambda: write_brief(conn, report))   # before anything long: the gazette builds at 06:35
    if up and datetime.now(ZoneInfo(config.TZ)).weekday() == 6:
        from . import evalq  # Sunday: refresh rolling set if >30d old, then run scoreboard + gap report
        step("eval_refresh", lambda: evalq.maybe_refresh_rolling(30))
        step("scoreboard", lambda: evalq.run("all", workers=1))
        step("gaps", lambda: telemetry.gap_report(conn, days=7, write_page=True))
    step("snapshot", snapshot)
    report["ended"] = db.now_utc()
    report["minutes"] = round((time.time() - t0) / 60, 1)
    pending = conn.execute("SELECT COUNT(*) FROM work WHERE status='pending'").fetchone()[0]
    report["backlog"] = pending
    status = "ok" if not report["errors"] else "error"
    conn.execute("INSERT INTO runs(kind, started_at, ended_at, status, stats) VALUES ('sleep',?,?,?,?)",
                 (report["started"], report["ended"], status, json.dumps(report, default=str)))
    conn.commit()
    (config.STATE / "last-sleep.json").write_text(json.dumps(report, indent=1, default=str))
    c = report["steps"].get("consolidate", {}).get("out", {})
    print(f"brain sleep {status}: {report['minutes']} min · items {c.get('done', 0)} done, "
          f"{c.get('failed', 0)} failed · backlog {pending}" + (f" · errors: {report['errors']}" if report["errors"] else ""))
    return 0 if status == "ok" else 1
