#!/usr/bin/env python3
"""Claude Code UserPromptSubmit hook: add what the house brain remembers about this prompt.

stdin: hook JSON ({"prompt": ..., "session_id": ..., ...}). stdout: hookSpecificOutput JSON, or nothing.
Fails open: any problem (daemon down, timeout, short prompt) prints nothing and exits 0.
Off switch: BRAIN_CLAUDE_HOOK=0 in the environment.
"""
import json
import os
import re
import socket
import sys

SOCK = os.path.expanduser("~/.local/state/brain/brain.sock")
MAX_CHARS = int(os.environ.get("BRAIN_CLAUDE_HOOK_MAX", "1500"))
MIN_SCORE = float(os.environ.get("BRAIN_CLAUDE_HOOK_MIN_SCORE", "0.45"))
SKIP = re.compile(r"^\s*(/|!|#)|^\s*(ok|okay|thanks|thank you|ty|yes|no|yep|nope|go|continue|go on|proceed|do it|"
                  r"sounds good|great|nice|cool|k|kk)\s*[.!]?\s*$", re.I)


def main() -> int:
    if os.environ.get("BRAIN_CLAUDE_HOOK", "1") in ("0", "false", "no"):
        return 0
    try:
        payload = json.load(sys.stdin)
    except Exception:  # noqa: BLE001
        return 0
    prompt = str(payload.get("prompt") or "")
    # pasted blocks are material, not the question; keep the owner's own words
    prompt = re.sub(r"<pasted_content[^>]*>.*?</pasted_content[^>]*>", " ", prompt, flags=re.S)
    q = " ".join(prompt.split())[:600]
    if len(q) < 12 or SKIP.match(q) or not os.path.exists(SOCK):
        return 0
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        s.connect(SOCK)
        req = {"cmd": "recall", "q": q, "k": 6, "render": True, "max_chars": MAX_CHARS, "touch": True,
               "min_score": MIN_SCORE, "rerank_pool": 24, "width": 220, "agent": "claude"}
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
        return 0
    text = (resp.get("text") or "").strip() if resp.get("ok") else ""
    if not text:
        return 0
    first, _, rest = text.partition("\n")
    title = first.replace("🧠", "").strip().rstrip(":")
    ctx = (f"House brain — {title} (dated facts from every agent's memory and conversations; "
           f"⟲ = what a fact replaced; old dates: verify live state before acting):\n{rest}\n"
           "More: `brain recall|when|why|episodes \"…\"`, `brain show <id>`; teach it with `brain remember`.")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": ctx}}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 — never block the prompt
        sys.exit(0)
