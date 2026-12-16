"""Work runner: claim queued notes / episode slices, extract facts, reconcile into memory."""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, db, delta, embed, extract, llm, reconcile, sources
from .index import VecIndex

log = logging.getLogger("brain")
_CLAIM = threading.Lock()
# The model or the embedder failed, not the item. 2026-11-04: vault-cr-daemon was down after a reboot (crash-loop
# guard tripped), every item died at reconcile with ConnectionRefusedError, each death burned an attempt, and 321
# items were marked failed for good while :8888 was healthy. These never count against an item.
INFRA_ERRORS = (llm.LLMDown, embed.EmbedError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError,
                FileNotFoundError, socket.timeout, TimeoutError)
INFRA_STOP_AFTER = 3   # consecutive infrastructure failures (any worker) stop the run; the next sleep/nap retries


def requeue_stale(conn, hours: float = 1.0) -> int:
    """Hand back items a crashed run left 'running' (an item never takes an hour; a live run's items stay)."""
    n = conn.execute("UPDATE work SET status='pending' WHERE status='running' AND "
                     "(claimed_at IS NULL OR claimed_at < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?))",
                     (f"-{int(hours * 60)} minutes",)).rowcount
    conn.commit()
    return n


def _claim(conn, tiers: tuple[int, ...], kinds: tuple[str, ...]):
    """Atomic across threads AND processes: only one UPDATE ... WHERE status='pending' can win a row."""
    with _CLAIM:
        for _ in range(20):
            row = conn.execute(
                f"""SELECT * FROM work WHERE status='pending' AND tier IN ({','.join('?' * len(tiers))})
                    AND kind IN ({','.join('?' * len(kinds))})
                    ORDER BY tier, src_date, ref LIMIT 1""", (*tiers, *kinds)).fetchone()
            if row is None:
                return None
            won = conn.execute("UPDATE work SET status='running', attempts=attempts+1, claimed_at=? "
                               "WHERE ref=? AND status='pending'", (db.now_utc(), row["ref"])).rowcount
            conn.commit()
            if won == 1:
                return conn.execute("SELECT * FROM work WHERE ref=?", (row["ref"],)).fetchone()
        return None


def _split_chunk(ch: extract.Chunk) -> list[extract.Chunk]:
    """Halve a dense chunk that hit max_tokens=16000 during extraction, preserving episode turn spans."""
    text = ch.text
    mid = len(text) // 2
    if ch.spans and len(ch.spans) >= 2:
        cut_i = next((i for i, (s, e, _, _) in enumerate(ch.spans) if e >= mid and i > 0), len(ch.spans) // 2)
        cut_pos = ch.spans[cut_i][0]
        left_spans = ch.spans[:cut_i]
        right_spans = [(s - cut_pos, e - cut_pos, ts, role) for s, e, ts, role in ch.spans[cut_i:]]
        return [
            extract.Chunk(text[:cut_pos], ch.header + " (a)", ch.source_ref, ch.src_date, ch.kind, left_spans, ch.src_ts),
            extract.Chunk(text[cut_pos:], ch.header + " (b)", ch.source_ref, ch.src_date, ch.kind, right_spans, ch.src_ts),
        ]
    nl = text.find("\n", mid)
    cut = nl + 1 if 0 < nl < len(text) - 200 else mid
    return [
        extract.Chunk(text[:cut], ch.header + " (a)", ch.source_ref, ch.src_date, ch.kind, [], ch.src_ts),
        extract.Chunk(text[cut:], ch.header + " (b)", ch.source_ref, ch.src_date, ch.kind, [], ch.src_ts),
    ]


def _process(conn, ix: VecIndex, item) -> dict:
    meta = json.loads(item["meta"] or "{}")
    learned_text = None
    dstats: dict = {}
    if item["kind"] == "note":
        path = Path(item["source_ref"])
        if not path.exists():
            return {"skipped": "note gone"}
        text = path.read_text(errors="replace")
        kind, ts = meta.get("kind", "note"), sources.note_ts(path, text)
        # delta learning (2026-11-19): a note learned before is read again only where it changed
        d = delta.compute(conn, str(path), text) if config.DELTA else delta.Delta(full=True)
        dstats = d.stats() if config.DELTA else {}
        if d.full:
            chunks = extract.note_chunks(str(path), text, item["src_date"], kind, src_ts=ts)
        elif d.text:
            chunks = extract.delta_chunks(str(path), d.text, item["src_date"], kind, src_ts=ts)
        else:
            chunks = []   # only frontmatter / deleted lines / renamed headings changed: nothing new to learn
        learned_text = text
    else:
        chunks = extract.episode_chunks(conn, item["source_ref"], int(meta["lo"]), int(meta["hi"]))
    total = {"chunks": len(chunks), "raw": 0, "kept": 0, "no_quote": 0, "not_owner": 0, "secret": 0,
             "low_conf": 0, "llm_s": 0.0}
    for k in ("changed_chars", "total_chars"):
        if k in dstats:
            total[k] = dstats[k]
    if dstats:
        total["delta_items" if dstats.get("delta") else "full_items"] = 1
    queue = list(chunks)
    while queue:
        ch = queue.pop(0)
        try:
            cands, st = extract.extract(ch)
        except llm.LLMError as e:
            if "cut off at max_tokens" in str(e) and len(ch.text) > 4000:
                log.info("consolidate: splitting oversized chunk (%d chars) after max_tokens cutoff: %s",
                         len(ch.text), ch.header[:80])
                queue = _split_chunk(ch) + queue
                total["chunks"] += 1
                continue
            raise
        for k in ("raw", "kept", "no_quote", "not_owner", "secret", "low_conf"):
            total[k] += st.get(k, 0)
        total["llm_s"] += st["usage"].get("elapsed_s", 0)
        counts = reconcile.reconcile(conn, ix, cands, ch.header)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
    if item["kind"] == "episode":
        sources._cursor_set(conn, f"x:{item['source_ref']}", str(meta["hi"]))
    if learned_text is not None:   # this version is now the baseline the next change is compared with
        delta.remember(conn, item["source_ref"], sources.sha(learned_text), learned_text)
        conn.commit()
    return total


def run(limit: int = 0, workers: int | None = None, deadline: float | None = None,
        tiers: tuple[int, ...] = (0, 1, 2, 3, 4), kinds: tuple[str, ...] = ("note", "episode")) -> dict:
    """Process up to `limit` items (0 = all) before `deadline` (epoch). Returns run stats.
    Tier 0 (CURRENT.md, `brain learn` requests) comes first: until 2026-11-08 the default left it out, so the nightly
    sleep never learned CURRENT.md — six nights of versions were queued and skipped as "newer version queued"."""
    workers = workers or config.WORKERS
    main = db.open_db()
    requeue_stale(main)
    stats = {"done": 0, "failed": 0, "retry": 0, "facts": {}, "started": db.now_utc()}
    if not embed.healthy(wait_s=90, start=True):
        # reconcile needs embeddings for every item: without them nothing can be learned, so say so and stop
        stats["stopped"] = "embedder (vault-cr-daemon) down: nothing consolidated"
        stats["ended"] = db.now_utc()
        log.error("consolidate: %s", stats["stopped"])
        main.execute("INSERT INTO runs(kind, started_at, ended_at, status, stats) VALUES (?,?,?,?,?)",
                     ("consolidate", stats["started"], stats["ended"], "error", json.dumps(stats)))
        main.commit()
        return stats
    ix = VecIndex.load(main)
    lock = threading.Lock()
    taken = [0]
    down = [0]              # consecutive infrastructure failures across workers
    stop = threading.Event()

    def worker(n: int):
        conn = db.open_db()
        while not stop.is_set():
            if deadline and time.time() > deadline:
                return
            with lock:
                if limit and taken[0] >= limit:
                    return
                taken[0] += 1
            if config.POLITE:
                w = llm.wait_polite()
                if w:
                    with lock:
                        stats["yielded_s"] = stats.get("yielded_s", 0) + w
            item = _claim(conn, tiers, kinds)
            if item is None:
                return
            t0 = time.time()
            try:
                res = _process(conn, ix, item)
                conn.execute("UPDATE work SET status='done', done_at=?, n_facts=?, error=NULL WHERE ref=?",
                             (db.now_utc(), res.get("kept", 0), item["ref"]))
                conn.commit()
                with lock:
                    stats["done"] += 1
                    down[0] = 0
                    for k, v in res.items():
                        if isinstance(v, (int, float)):
                            stats["facts"][k] = round(stats["facts"].get(k, 0) + v, 1)
                log.info("done %s in %.0fs %s", item["ref"][:110], time.time() - t0,
                         {k: v for k, v in res.items() if v})
            except INFRA_ERRORS as e:
                conn.rollback()
                # hand the item back untouched: the claim's attempt is undone, the item stays pending
                conn.execute("UPDATE work SET status='pending', attempts=MAX(attempts - 1, 0), error=? WHERE ref=?",
                             (f"infra: {type(e).__name__}: {e}"[:500], item["ref"]))
                conn.commit()
                with lock:
                    stats["retry"] += 1
                    down[0] += 1
                    n_down = down[0]
                log.error("infra fail %s: %s: %s (%d in a row)", item["ref"][:110], type(e).__name__, e, n_down)
                if n_down >= INFRA_STOP_AFTER:
                    with lock:
                        stats["stopped"] = (f"{n_down} infrastructure failures in a row ({type(e).__name__}: "
                                            f"{str(e)[:120]}); workers stopped, items stay pending")
                    stop.set()
                    return
                time.sleep(20)
            except Exception as e:  # noqa: BLE001
                conn.rollback()
                final = item["attempts"] >= 3 or isinstance(e, (KeyError, ValueError))
                conn.execute("UPDATE work SET status=?, error=? WHERE ref=?",
                             ("failed" if final else "pending", f"{type(e).__name__}: {e}"[:500], item["ref"]))
                conn.commit()
                with lock:
                    stats["failed" if final else "retry"] += 1
                log.warning("fail %s: %s: %s", item["ref"][:110], type(e).__name__, e)
                if isinstance(e, llm.LLMError) and not llm.healthy():
                    log.error("LLM endpoint down; worker %d stops", n)
                    return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(workers):
            pool.submit(worker, i)
    stats["ended"] = db.now_utc()
    main.execute("INSERT INTO runs(kind, started_at, ended_at, status, stats) VALUES (?,?,?,?,?)",
                 ("consolidate", stats["started"], stats["ended"], "error" if stats.get("stopped") else "ok",
                  json.dumps(stats)))
    main.commit()
    return stats
