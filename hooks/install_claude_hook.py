#!/usr/bin/env python3
"""Owner-run installer: add the brain's UserPromptSubmit hook to ~/.claude/settings.json.

Claude's own settings are off-limits to Claude (auto-mode self-modification guard), so the owner runs
this once:   ! python3 ./hooks/install_claude_hook.py
It backs the file up, adds one hook entry (idempotent), checks the JSON parses, and changes nothing else.
Undo:        ! python3 ./hooks/install_claude_hook.py --remove
"""
import json
import os
import shutil
import sys
import time

P = os.path.expanduser("~/.claude/settings.json")
CMD = f"python3 {Path(__file__).resolve().parent / 'claude_prompt.py'}"


def main() -> int:
    remove = "--remove" in sys.argv
    d = json.load(open(P))
    before = json.dumps({k: v for k, v in d.items() if k != "hooks"}, sort_keys=True)
    bak = f"{P}.bak-{time.strftime('%Y%m%d-%H%M%S')}-brain"
    shutil.copy2(P, bak)
    hooks = d.setdefault("hooks", {})
    ups = hooks.setdefault("UserPromptSubmit", [])
    present = any(h.get("command") == CMD for e in ups for h in e.get("hooks", []))
    if remove:
        hooks["UserPromptSubmit"] = [e for e in ups if not any(h.get("command") == CMD for h in e.get("hooks", []))]
        if not hooks["UserPromptSubmit"]:
            del hooks["UserPromptSubmit"]
        if not hooks:
            del d["hooks"]
    elif not present:
        ups.append({"hooks": [{"type": "command", "command": CMD, "timeout": 5}]})
    tmp = P + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    check = json.load(open(tmp))
    after = json.dumps({k: v for k, v in check.items() if k != "hooks"}, sort_keys=True)
    if before != after:
        os.remove(tmp)
        print("aborted: something besides hooks would change; settings untouched")
        return 1
    os.replace(tmp, P)
    state = "removed" if remove else ("already present" if present else "added")
    print(f"brain prompt hook {state}. Backup: {bak}\nOpen /hooks once (or restart Claude Code) so it loads.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
