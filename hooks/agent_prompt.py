#!/usr/bin/env python3
"""Universal agent prompt hook (Codex UserPromptSubmit / Cursor beforeSubmitPrompt / Antigravity PreInvocation):
inject what the house brain remembers about this prompt.

Fail-open: any problem (daemon down, timeout, short prompt) prints nothing and exits 0.
Off switch: BRAIN_AGENT_HOOK=0 in the environment (BRAIN_AGY_HOOK=0 for antigravity).
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path

SOCK = os.path.expanduser("~/.local/state/brain/brain.sock")
MAX_CHARS = int(os.environ.get("BRAIN_AGENT_HOOK_MAX", "1500"))
MIN_SCORE = float(os.environ.get("BRAIN_AGENT_HOOK_MIN_SCORE", "0.45"))
SKIP = re.compile(
    r"^\s*(/|!|#)|^\s*(ok|okay|thanks|thank you|ty|yes|no|yep|nope|go|continue|go on|proceed|do it|"
    r"sounds good|great|nice|cool|k|kk)\s*[.!]?\s*$",
    re.I,
)
FACT_ID = re.compile(r"\bf[0-9a-f]{8}\b")
AGY_STATE_FALLBACK = os.path.expanduser("~/.local/state/brain/agy-hook-state.json")
AGY_PROBE_LOG = os.path.expanduser("~/.local/state/brain/agy-hook-probe.jsonl")
AGY_MAX_CONVERSATIONS = 50


def _agy_probe(payload: dict) -> None:
    """Append sanitized payload metadata to the probe log (never secrets or prompt text)."""
    try:
        last = payload.get("lastUserInput")
        if last is None:
            last = payload.get("prompt")
        if last is None:
            last = payload.get("user_prompt")
        rec = {
            "keys": sorted(str(k) for k in payload.keys()),
            "invocationNum": payload.get("invocationNum"),
            "lastUserInputLen": len(str(last)) if last is not None else 0,
        }
        os.makedirs(os.path.dirname(AGY_PROBE_LOG), exist_ok=True)
        with open(AGY_PROBE_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _agy_state_path(payload: dict) -> Path:
    art = payload.get("artifactDirectoryPath")
    if isinstance(art, str) and art:
        try:
            p = Path(art)
            if p.is_dir():
                scratch = p / "scratch"
                try:
                    scratch.mkdir(parents=True, exist_ok=True)
                except Exception:  # noqa: BLE001
                    pass
                return scratch / ".hook_state.json"
        except Exception:  # noqa: BLE001
            pass
    return Path(AGY_STATE_FALLBACK)


def _agy_load_state(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
    except Exception:  # noqa: BLE001
        pass
    return {}


def _agy_save_state(path: Path, state: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(f"{path}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass


def _agy_prune(state: dict) -> dict:
    """Keep only the most recent AGY_MAX_CONVERSATIONS conversations."""
    if len(state) <= AGY_MAX_CONVERSATIONS:
        return state
    items = sorted(
        state.items(),
        key=lambda kv: (kv[1].get("last_seen", 0) if isinstance(kv[1], dict) else 0),
        reverse=True,
    )
    return dict(items[:AGY_MAX_CONVERSATIONS])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=("codex", "cursor", "antigravity"), default="codex")
    args = ap.parse_args()
    if os.environ.get("BRAIN_AGENT_HOOK", "1") in ("0", "false", "no"):
        if args.agent == "antigravity":
            print("{}")
        return 0
    if args.agent == "antigravity" and os.environ.get("BRAIN_AGY_HOOK", "1") in ("0", "false", "no"):
        print("{}")
        return 0
    try:
        payload = json.load(sys.stdin)
    except Exception:  # noqa: BLE001
        if args.agent == "antigravity":
            print("{}")
        return 0
    if not isinstance(payload, dict):
        if args.agent == "antigravity":
            print("{}")
        return 0
    if args.agent == "antigravity":
        if os.environ.get("BRAIN_AGY_PROBE") == "1":
            _agy_probe(payload)
        if "invocationNum" in payload and payload.get("invocationNum") not in (0, None):
            print("{}")
            return 0
        prompt = str(
            payload.get("lastUserInput")
            or payload.get("prompt")
            or payload.get("user_prompt")
            or ""
        )
    else:
        prompt = str(payload.get("prompt") or payload.get("user_prompt") or "")
    prompt = re.sub(r"<pasted_content[^>]*>.*?</pasted_content[^>]*>", " ", prompt, flags=re.S)
    q = " ".join(prompt.split())[:600]
    if len(q) < 12 or SKIP.match(q) or not os.path.exists(SOCK):
        if args.agent == "antigravity":
            print("{}")
        return 0
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.5)
        s.connect(SOCK)
        req = {
            "cmd": "recall",
            "q": q,
            "k": 6,
            "render": True,
            "max_chars": MAX_CHARS,
            "touch": True,
            "min_score": MIN_SCORE,
            "rerank_pool": 24,
            "width": 220,
            "agent": args.agent,
        }
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n") and len(buf) < 2_000_000:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        s.close()
        resp = json.loads(buf.decode()) if buf else {}
    except Exception:  # noqa: BLE001
        if args.agent == "antigravity":
            print("{}")
        return 0
    text = (resp.get("text") or "").strip() if resp.get("ok") else ""
    if not text:
        if args.agent == "antigravity":
            print("{}")
        return 0
    first, _, rest = text.partition("\n")
    title = first.replace("🧠", "").strip().rstrip(":")
    ctx = (
        f"House brain — {title} (dated facts from every agent's memory and conversations; "
        f"⟲ = what a fact replaced; old dates: verify live state before acting):\n{rest}\n"
        'More: `brain recall|when|why|episodes "…"`, `brain show <id>`; teach it with `brain remember`.'
    )
    if args.agent == "codex":
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": ctx}}))
    elif args.agent == "cursor":
        print(json.dumps({"continue": True, "additional_context": ctx}))
    else:
        # Antigravity PreInvocation: per-conversation dedupe + trajectory cap.
        try:
            max_turns = int(os.environ.get("BRAIN_AGY_MAX_TURNS", "6"))
        except Exception:  # noqa: BLE001
            max_turns = 6
        conv_id = str(payload.get("conversationId") or "default")
        state_path = _agy_state_path(payload)
        lock_path = Path(f"{state_path}.lock")
        lock_fh = None
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            lock_fh = open(lock_path, "a+", encoding="utf-8")
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except Exception:  # noqa: BLE001
            if lock_fh is not None:
                try:
                    lock_fh.close()
                except Exception:  # noqa: BLE001
                    pass
                lock_fh = None
        try:
            state = _agy_load_state(state_path)
            conv = state.get(conv_id)
            if not isinstance(conv, dict):
                conv = {}
            seen_ids = conv.get("seen_ids")
            if not isinstance(seen_ids, list):
                seen_ids = []
            injected_turns = conv.get("injected_turns")
            if not isinstance(injected_turns, int):
                injected_turns = 0
            if injected_turns >= max_turns:
                print("{}")
                return 0
            fact_ids = FACT_ID.findall(text)
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            seen_hashes = conv.get("seen_hashes")
            if not isinstance(seen_hashes, list):
                seen_hashes = []
            if (fact_ids and all(fid in seen_ids for fid in fact_ids)) or text_hash in seen_hashes:
                print("{}")
                return 0
            for fid in fact_ids:
                if fid not in seen_ids:
                    seen_ids.append(fid)
            if text_hash not in seen_hashes:
                seen_hashes.append(text_hash)
            conv["seen_ids"] = seen_ids
            conv["seen_hashes"] = seen_hashes
            conv["injected_turns"] = injected_turns + 1
            conv["last_seen"] = __import__("time").time()
            state[conv_id] = conv
            state = _agy_prune(state)
            _agy_save_state(state_path, state)
        finally:
            if lock_fh is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    lock_fh.close()
                except Exception:  # noqa: BLE001
                    pass
        print(json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": ctx}}], "terminationBehavior": ""}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        if "--agent" in sys.argv:
            try:
                idx = sys.argv.index("--agent")
                if idx + 1 < len(sys.argv) and sys.argv[idx + 1] == "antigravity":
                    print("{}")
            except Exception:  # noqa: BLE001
                pass
        sys.exit(0)