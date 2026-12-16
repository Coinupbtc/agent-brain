"""Warm recall daemon: fact vectors in RAM, answers in milliseconds over a unix socket.

Protocol (one JSON request per connection, newline-terminated):
  {"cmd":"ping"} | {"cmd":"status"} | {"cmd":"reload"}
  {"cmd":"recall","q":"...","k":6,"at":null,"mode":"recall","touch":true,"render":true,"max_chars":1500,
   "rerank":true,"min_score":0.0}
Reloads by itself when the brain's generation counter moves (any fact written).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import threading
import time

from . import config, db, recall
from .index import VecIndex

log = logging.getLogger("brain")
_running = True


class State:
    def __init__(self):
        self.conn = db.open_db()
        # touches go through their own short-fuse connection: a busy writer (nightly sleep) must never stall recall
        self.wconn = db.connect(timeout_s=0.2)
        self.gen = -1
        self.ix: VecIndex | None = None
        self.loaded_at = 0.0
        self.served = 0
        self._lock = threading.Lock()
        self._reloading = False

    def _start_bg_reload(self, target_gen: int) -> None:
        with self._lock:
            if self._reloading:
                return
            self._reloading = True

        def _worker() -> None:
            t0 = time.time()
            c = None
            try:
                c = db.open_db(readonly=True)
                new_ix = VecIndex.load(c)
                g_now = db.generation(c)
                with self._lock:
                    self.ix = new_ix
                    self.gen = max(target_gen, g_now)
                    self.loaded_at = time.time()
                log.info("daemon: bg-loaded %d vectors (gen %d) in %.0f ms",
                         len(new_ix.rids), self.gen, (time.time() - t0) * 1000)
            except Exception as e:  # noqa: BLE001
                log.warning("daemon: bg reload failed: %s: %s", type(e).__name__, e)
            finally:
                if c is not None:
                    c.close()
                with self._lock:
                    self._reloading = False

        threading.Thread(target=_worker, name="brain-vec-reload", daemon=True).start()

    def fresh(self, force_full: bool = False) -> VecIndex:
        g = db.generation(self.conn)
        with self._lock:
            if self.ix is None or force_full:
                t0 = time.time()
                self.ix = VecIndex.load(self.conn)
                self.gen = g
                self.loaded_at = time.time()
                log.info("daemon: loaded %d vectors (gen %d) in %.0f ms",
                         len(self.ix.rids), g, (time.time() - t0) * 1000)
                return self.ix
            if g == self.gen:
                return self.ix
            t0 = time.time()
            added, need_full = self.ix.refresh_delta(self.conn)
            if not need_full:
                self.gen = g
                self.loaded_at = time.time()
                if added:
                    log.info("daemon: delta-loaded +%d vectors (%d total, gen %d) in %.0f ms",
                             added, len(self.ix.rids), g, (time.time() - t0) * 1000)
                return self.ix
            cur_ix = self.ix
        # Needs full reload (vector overwrite/delete): serve immediately from cur_ix while reloading in background
        self._start_bg_reload(g)
        return cur_ix


def handle(st: State, req: dict) -> dict:
    cmd = (req.get("cmd") or "").lower()
    if cmd == "ping":
        return {"ok": True, "pid": os.getpid()}
    if cmd == "reload":
        st.fresh(force_full=True)
        return {"ok": True, "gen": st.gen}
    if cmd == "status":
        ix = st.fresh()
        return {"ok": True, "pid": os.getpid(), "gen": st.gen, "vectors": len(ix.rids) if ix else 0,
                "served": st.served, "loaded_at": st.loaded_at}
    if cmd == "recall":
        q = (req.get("q") or "").strip()
        if not q:
            return {"ok": False, "error": "empty query"}
        ix = st.fresh()
        t0 = time.time()
        res = recall.query(q, k=int(req.get("k") or 6), at=req.get("at"), mode=req.get("mode") or "recall",
                           touch=False, deep=bool(req.get("deep", False)), conn=st.conn,
                           ix=ix, rerank=bool(req.get("rerank", True)),
                           embed_timeout=float(req.get("embed_timeout") or 1.5),
                           rerank_pool=int(req.get("rerank_pool") or 30))
        ms = float(req.get("min_score") or 0)
        raw_top = max((float(f.get("score") or 0.0) for f in res["facts"]), default=0.0)
        if ms:
            # scores are only calibrated with the cross-encoder; without it, stay quiet rather than inject noise.
            # Check raw calibrated relevance (rel) too so dormant facts that truly answer a query aren't dropped.
            res["facts"] = ([f for f in res["facts"]
                             if f["score"] >= ms or (f["status"] == "dormant" and (f.get("rel") or 0) >= ms + 0.12)]
                            if res.get("reranked") else [])
        agent = str(req.get("agent") or "unknown")[:32]
        elapsed_ms = int((time.time() - t0) * 1000)
        if req.get("touch", True):
            import hashlib
            qh = hashlib.sha256(q.encode("utf-8", errors="replace")).hexdigest()[:12]
            if res["facts"]:
                recall._touch(st.wconn, [f["id"] for f in res["facts"][:6]],
                              detail={"agent": agent, "q_hash": qh, "top_score": round(raw_top, 3)})
            try:
                from . import telemetry
                telemetry.log_recall(st.wconn, agent=agent, q=q, mode=res.get("mode") or "recall",
                                     n_hits=len(res["facts"]), top_score=round(raw_top, 4), ms=elapsed_ms)
            except Exception:  # noqa: BLE001 — telemetry must never break recall
                pass
        st.served += 1
        out = {"ok": True, "ms": elapsed_ms, "n": len(res["facts"]), "result": res}
        if req.get("render"):
            out["text"] = recall.render(res, width=int(req.get("width") or 240),
                                        max_chars=int(req.get("max_chars") or 0), header=True) if res["facts"] else ""
        return out
    return {"ok": False, "error": f"unknown cmd {cmd}"}


def serve() -> int:
    config.STATE.mkdir(parents=True, exist_ok=True)
    path = config.SOCKET
    if path.exists():
        path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    os.chmod(path, 0o600)
    srv.listen(16)
    srv.settimeout(1.0)
    st = State()
    st.fresh()
    log.info("daemon: listening on %s pid=%d", path, os.getpid())

    def _stop(*_):
        global _running
        _running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        while _running:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(10)
                try:
                    buf = b""
                    while not buf.endswith(b"\n") and len(buf) < 200_000:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf += chunk
                    req = json.loads(buf.decode()) if buf else {}
                    resp = handle(st, req if isinstance(req, dict) else {})
                except Exception as e:  # noqa: BLE001 — one bad request never kills recall
                    log.warning("daemon: request failed: %s: %s", type(e).__name__, e)
                    resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                try:
                    conn.sendall((json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode())
                except OSError:
                    pass
    finally:
        srv.close()
        if path.exists():
            path.unlink()
    return 0


def ask(req: dict, timeout: float = 2.0) -> dict:
    """Client helper (hooks import this file's logic by copy to stay dependency-free)."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(config.SOCKET))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode()) if buf else {"ok": False, "error": "empty reply"}
    finally:
        s.close()
