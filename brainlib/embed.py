"""Embeddings + rerank via the warm vault-cr-daemon (shares its resident ONNX models; no new RAM)."""
from __future__ import annotations

import base64
import json
import socket

import numpy as np

from . import config

MODEL = "arctic-m"


class EmbedError(RuntimeError):
    pass


def _ask(req: dict, timeout: float) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(config.CR_SOCKET))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
    finally:
        s.close()
    resp = json.loads(buf.decode()) if buf else {}
    if not resp.get("ok"):
        raise EmbedError(resp.get("error") or "no reply from vault-cr-daemon")
    return resp


def healthy(wait_s: float = 0.0, start: bool = False) -> bool:
    """True when the embedder answers. 2026-11-04 lesson: with vault-cr-daemon down (crash-loop guard tripped
    after a reboot) every item failed at reconcile and 321 were marked failed for good while :8888 was fine.
    With start=True, ask systemd to start the daemon once, then wait up to wait_s for it."""
    import subprocess
    import time
    deadline = time.time() + wait_s
    tried = False
    while True:
        try:
            embed(["ping"], timeout=5.0)
            return True
        except Exception:  # noqa: BLE001
            pass
        if start and not tried:
            tried = True
            # 2026-11-25: the daemon lives on spark3; node1 reaches it through vault-cr-tunnel.service. Starting the
            # old node1 unit would steal cr.sock and load ~930 MB here (it is guarded off anyway).
            subprocess.run(["systemctl", "--user", "start", "vault-cr-tunnel.service"], capture_output=True, timeout=30)
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "spark3",
                            "systemctl --user start vault-cr-daemon.service"], capture_output=True, timeout=30)
        if time.time() >= deadline:
            return False
        time.sleep(5)


def embed(texts: list[str], query: bool = False, timeout: float = 30.0, batch: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        r = _ask({"cmd": "embed", "texts": part, "query": query}, timeout)
        if r.get("model") != MODEL:
            raise EmbedError(f"daemon embedder is {r.get('model')}, brain expects {MODEL}")
        out.append(np.frombuffer(base64.b64decode(r["b64"]), dtype=np.float32).reshape(r["n"], r["dim"]))
    return np.vstack(out) if out else np.zeros((0, 768), dtype=np.float32)


def embed_query(q: str, timeout: float = 2.0) -> np.ndarray:
    return embed([q], query=True, timeout=timeout)[0]


def rerank(q: str, passages: list[str], timeout: float = 3.0) -> list[float]:
    return _ask({"cmd": "rerank", "q": q, "passages": passages[:64]}, timeout)["scores"]


def to_blob(v: np.ndarray) -> bytes:
    return np.ascontiguousarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)
