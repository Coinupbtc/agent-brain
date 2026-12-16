"""Local chat model client (OpenAI-compatible :8888) with enforced JSON schema output."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config

_MODEL: dict[str, str] = {}
_log = logging.getLogger("brain")


class LLMError(RuntimeError):
    pass


class LLMDown(LLMError):
    """The endpoint itself failed (refused, timed out, 5xx, no model): the work is fine, the model is not.
    Callers must not count it against an item (2026-11-04: 321 items were failed for good this way)."""


def _get(path: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(config.LLM_URL.rstrip("/") + path, timeout=timeout) as r:
        return json.load(r)


def model_id() -> str:
    if config.LLM_MODEL:
        return config.LLM_MODEL
    if "id" not in _MODEL:
        data = _get("/models").get("data") or []
        if not data:
            raise LLMError("no model on " + config.LLM_URL)
        _MODEL["id"] = data[0]["id"]
    return _MODEL["id"]


def healthy(wait_s: float = 0.0) -> bool:
    """True when the endpoint lists a model. Optionally wait (cold loads take minutes)."""
    deadline = time.time() + wait_s
    while True:
        try:
            _MODEL.pop("id", None)
            model_id()
            return True
        except Exception:  # noqa: BLE001
            if time.time() >= deadline:
                return False
            time.sleep(30)


_OWN = {"n": 0}
_OWN_LOCK = threading.Lock()
_REQ_START = re.compile(r"^req (\d+) plan:", re.M)
_REQ_DONE = re.compile(r"^req (\d+) session \S+: prompt", re.M)
_RANK_DONE = re.compile(r"^serve: req (\d+) session \S+: prompt", re.M)


def _tail(path: Path, n: int = 131072) -> str | None:
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


def _dsgb10_inflight() -> int | None:
    """Requests in flight on Pico's dsgb10 frontend, from its logs (it serves no load numbers: /health is "ok").
    The frontend logs `req N plan: …` when a request starts and `req N session …: prompt …` when it answers; rank 0
    logs `serve: req N session …: prompt …` when the engine finishes it. A request is done when EITHER says so (a client
    that gave up leaves no frontend line: req 2092 on 2026-11-19 looked in flight forever). Only the last 32 request ids
    count."""
    front = Path(os.environ.get("BRAIN_ENGINE_LOG", str(config.HOME / "dsgb10/service/logs/front.log")))
    tail = _tail(front)
    if tail is None:
        return None
    rank = _tail(front.with_name("rank.0.log"), 262144) or ""
    started = {int(x) for x in _REQ_START.findall(tail)}
    done = {int(x) for x in _REQ_DONE.findall(tail)} | {int(x) for x in _RANK_DONE.findall(rank)}
    top = max(started | done, default=0)
    return len({r for r in started - done if r > top - 32})


def load() -> dict:
    """Live engine load: {"connections", "waiting", "others", "known"}.
    TensorFold / vLLM-style engines report live.connections / live.waiting on /health. Pico's dsgb10 (DS4.1 TP4 since
    2026-11-15) answers /health with plain "ok": from then until 2026-11-19 every daytime nap read that as "engine in
    use (connections 0, waiting 0)" and skipped (58 naps in a row, silently), and the night's politeness never paused.
    For dsgb10 the in-flight count comes from its request log; anyone else's request in flight counts as waiting."""
    with _OWN_LOCK:
        own = _OWN["n"]
    try:
        base = config.LLM_URL.rstrip("/").rsplit("/v1", 1)[0]
        with urllib.request.urlopen(base + "/health", timeout=3) as r:
            raw = r.read()
        live = (json.loads(raw).get("live") or {})
        conn_n, wait_n = int(live.get("connections") or 0), int(live.get("waiting") or 0)
        return {"connections": conn_n, "waiting": wait_n, "others": max(0, conn_n - own), "known": True,
                "engine": "json"}
    except Exception:  # noqa: BLE001 — not a JSON health page
        pass
    if _is_dsgb10():
        n = _dsgb10_inflight()
        if n is not None:
            others = max(0, n - own)
            return {"connections": n, "waiting": others, "others": others, "known": True, "engine": "dsgb10"}
    return {"connections": 0, "waiting": 0, "others": 0, "known": False, "engine": "unknown"}


def busy(threshold: int | None = None) -> bool:
    """True when the brain should hold its next call. TensorFold-style engines: someone is QUEUED (all streams taken).
    dsgb10 (no queue numbers; 16 slots time-sliced): at least `threshold` other requests are in flight —
    config.POLITE_OTHERS, 1 by day (any chat or agent turn goes first), 3 in the nightly sleep (it yields when the engine
    is genuinely contended, not to every batch job)."""
    ld = load()
    if ld.get("engine") == "dsgb10":
        return ld["others"] >= (threshold or config.POLITE_OTHERS)
    return ld["waiting"] > 0


def idle(max_connections: int = 2) -> bool:
    """True when the engine is (nearly) unused: daytime naps only run then, so chat never waits on them.
    dsgb10's count is exact (requests, not idle keep-alive sockets): idle = nobody else in flight."""
    ld = load()
    if not ld["known"]:
        return False
    if _is_dsgb10():
        return ld["others"] == 0
    return ld["waiting"] == 0 and ld["connections"] <= max_connections


def wait_polite(max_s: float = 900, step: float = 15) -> float:
    """Batch work yields to everyone else: wait while anyone is queued. Returns seconds waited."""
    waited = 0.0
    while busy() and waited < max_s:
        time.sleep(step)
        waited += step
    return waited


_ENGINE: dict = {}


def _is_dsgb10() -> bool:
    """Pico's dsgb10 engine (owned_by "dsgb10", DS4.1 TP4 since 2026-11-15). Cached for a minute: this used to be one
    extra GET /models per call."""
    if _ENGINE.get("at", 0) > time.time() - 60:
        return _ENGINE["dsgb10"]
    try:
        d = _get("/models")
        v = any((m.get("owned_by") or "") == "dsgb10" for m in (d.get("data") or []))
    except Exception:
        v = False
    _ENGINE.update(at=time.time(), dsgb10=v)
    return v


def _engine_enforces_schema() -> bool:
    """False for an engine that only prompts the schema (Pico's dsgb10, owned_by "dsgb10", 2026-11-15): DS4.1 there
    answered the brain's prompts in prose. GLM / TensorFold enforce response_format, so their prompts stay as they were."""
    return not _is_dsgb10()


_NAMED = {"minimal": 25, "low": 35, "medium": 55, "high": 75, "xhigh": 90, "max": 100}


def thinking_fields(effort) -> dict:
    """Request fields for a thinking budget. `effort` is "none" (no thinking), a name, or an int 1-100.
    dsgb10 (DeepSeek-V4.1-1017) reads an integer budget 1-100 (its names: low=50, high=75, max=100); 2026-11-19 the
    brain's judgment calls ran at "high" = 75 and a 480-character digest thought ~7,500 tokens. Other engines get the
    nearest name (low / medium / high)."""
    if effort in (None, "none", 0, "0"):
        return {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    if isinstance(effort, str) and effort.strip().isdigit():
        effort = int(effort.strip())
    budget = effort if isinstance(effort, int) else _NAMED.get(str(effort).lower(), 75)
    budget = max(1, min(100, int(budget)))
    if _is_dsgb10():
        return {"reasoning_effort": budget}
    if isinstance(effort, str) and effort.lower() in ("low", "medium", "high"):
        return {"reasoning_effort": effort.lower()}
    return {"reasoning_effort": "low" if budget <= 40 else "medium" if budget <= 65 else "high"}


def _loads_lenient(content: str):
    """json.loads, then the same after stripping ``` fences / prose around the outermost {...}."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        t = content.strip()
        if t.startswith("```"):
            t = t.split("\n", 1)[1] if "\n" in t else ""
            t = t.rsplit("```", 1)[0]
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            return json.loads(t[i:j + 1])
        raise


def chat_json(system: str, user: str, schema: dict, *, name: str = "out", effort: str | int = "high",
              max_tokens: int = 16000, temperature: float = 0.2, retries: int = 2) -> tuple[dict, dict]:
    """Return (parsed JSON, usage). Raises LLMError after retries."""
    try:
        model = model_id()
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise LLMDown(f"{type(e).__name__}: {e}") from e
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": name, "schema": schema, "strict": True}},
    }
    if not _engine_enforces_schema():
        body["messages"][0]["content"] = system + (
            "\n\nOUTPUT CONTRACT: reply with exactly one JSON object that matches this JSON Schema and nothing else "
            "(no prose, no headings, no markdown fences):\n" + json.dumps(schema, separators=(",", ":")))
    # enable_thinking is the key the TensorFold template reads (2026-11-01 note in concurrent-vault-ingest)
    body.update(thinking_fields(effort))
    data = json.dumps(body).encode()
    last = ""
    runaway = False
    down = False
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(config.LLM_URL.rstrip("/") + "/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with _OWN_LOCK:
                _OWN["n"] += 1
            try:
                with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as r:
                    d = json.load(r)
            finally:
                with _OWN_LOCK:
                    _OWN["n"] -= 1
            choice = d["choices"][0]
            content = choice["message"].get("content") or ""
            if choice.get("finish_reason") == "length":
                if "reasoning_effort" in body:
                    runaway = True
                    break
                raise LLMError(f"cut off at max_tokens={max_tokens}")
            out = _loads_lenient(content)
            usage = d.get("usage") or {}
            usage["elapsed_s"] = round(time.time() - t0, 1)
            if usage["elapsed_s"] > 60:
                rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                _log.info("llm: %s %.0fs effort=%s completion=%s reasoning=%s", name, usage["elapsed_s"], effort,
                          usage.get("completion_tokens"), rt)
            return out, usage
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, LLMError, KeyError) as e:
            last = f"{type(e).__name__}: {e}"
            if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                break  # schema rejected: retrying won't help
            # the endpoint, not the prompt: refused / timed out / 5xx / gateway errors
            down = (isinstance(e, urllib.error.HTTPError) and e.code >= 500) or (
                isinstance(e, (TimeoutError, ConnectionError)) or
                (isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError)))
            if isinstance(e, LLMError) and "cut off" in str(e):
                break  # same prompt would run away again
            time.sleep(5 * (attempt + 1))
    if runaway:  # thinking ran past max_tokens: answer once without it rather than lose the work
        _log.warning("llm: %s thinking ran past %d tokens; retrying once without thinking", name, max_tokens)
        return chat_json(system, user, schema, name=name, effort="none", max_tokens=max_tokens,
                         temperature=temperature, retries=retries)
    if down:
        raise LLMDown(last)
    raise LLMError(last)
