"""Scoreboard: can each memory answer real questions? Same questions, same judge, same reference.

Systems (what an agent would have in hand):
  vault   — the vault's top-3 hits *opened* (chunk text, ~1200 chars each): the vault's best case,
            after the agent spends tool calls opening every hit
  brain   — the House-brain block exactly as the hooks inject it (≤1500 chars, zero tool calls)
  both    — vault + brain together (what local agents receive together)
Sets:
  vault200 — the existing 200 natural questions (gold = the note they were written from)
  tw       — time/why/now questions written from notes the brain has learned (built once, pinned)
Judge: the live chat model reads the gold note and the context and says whether the context answers
the question as the note does (partial / vague / outdated = no).

  brain eval build-tw [--n 40]      brain eval run [--set all|vault200|tw] [--limit N]
History: ~/.local/state/brain/eval/history.jsonl · last: last.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, db, llm, recall

EVAL = config.STATE / "eval"
Q200 = config.HOME / ".local/state/obsidian/question-eval/questions.json"
TW = EVAL / "tw.json"
TW_ROLLING = EVAL / "tw_rolling.json"

JUDGE = """You grade a memory system. You get a question, a REFERENCE note that holds the true answer, and the CONTEXT the memory system handed to an assistant. Decide if the CONTEXT alone lets the assistant answer the question correctly, the way the REFERENCE answers it.
- "yes" only if the needed facts are in the CONTEXT (wording may differ).
- "no" if they are missing, only partly there, too vague, or if the CONTEXT gives a different or outdated value.
Judge strictly; do not use outside knowledge."""

GEN = """You write test questions for a personal memory. From the note below, write up to 2 questions the owner might ask months later, whose answers are in the note:
- one about TIME or CHANGE ("when did…", "what was X before…", "what changed about…", "what was true on <date>…") if the note has dated facts or changes;
- one about WHY (a reason or decision) if the note gives a reason.
Use plain words, avoid copying the note's title. Give the short correct answer from the note. If the note has neither, return an empty list."""


GEN_WHEN = """You write ONE test question about TIME for a personal memory, from the note below: when something happened, when something changed, or what was true on a given date (e.g. "When did we switch X to Y?", "What did Z use before <date>?"). The answer must include the date or the time order and be stated in the note. If the note has no dates, return an empty list."""


def _judge_schema():
    return {"type": "object", "properties": {"answerable": {"type": "string", "enum": ["yes", "no"]},
                                             "reason": {"type": "string"}},
            "required": ["answerable", "reason"], "additionalProperties": False}


def _gen_schema():
    return {"type": "object", "properties": {"questions": {"type": "array", "items": {
        "type": "object", "properties": {"kind": {"type": "string", "enum": ["when", "why"]},
                                         "q": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["kind", "q", "answer"], "additionalProperties": False}}},
        "required": ["questions"], "additionalProperties": False}


def _sock(path: Path, req: dict, timeout: float = 20.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(path))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            c = s.recv(1 << 20)
            if not c:
                break
            buf += c
        return json.loads(buf.decode()) if buf else {}
    finally:
        s.close()


def ctx_vault(q: str) -> str:
    r = _sock(config.CR_SOCKET, {"cmd": "query", "q": q, "top": 3, "rerank": True})
    out = []
    for h in (r.get("hits") or [])[:3]:
        txt = " ".join((h.get("text") or h.get("snippet") or "").split())[:1200]
        out.append(f"[{h.get('path')}] {h.get('title') or ''} § {h.get('section') or ''}\n{txt}")
    return "\n\n".join(out)


def ctx_brain(q: str) -> str:
    r = _sock(config.SOCKET, {"cmd": "recall", "q": q, "k": 6, "render": True, "max_chars": config.HOOK_MAX_CHARS,
                              "touch": False, "rerank_pool": 24, "width": 220, "min_score": 0.45})
    return (r.get("text") or "") if r.get("ok") else ""


def judge(q: str, ref: str, ctx: str) -> bool:
    if not ctx.strip():
        return False
    user = f"QUESTION: {q}\n\nREFERENCE:\n{ref[:3500]}\n\nCONTEXT:\n{ctx[:5000]}\n\nAnswer yes or no."
    out, _ = llm.chat_json(JUDGE, user, _judge_schema(), name="grade", effort="none", max_tokens=800,
                           temperature=0.0)
    return out.get("answerable") == "yes"


def _ref(path: str) -> str:
    p = Path(path) if path.startswith("/") else config.VAULT / path
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def build_tw(n: int = 40, seed: int = 7) -> dict:
    conn = db.open_db(readonly=True)
    try:
        notes = [r[0] for r in conn.execute(
            "SELECT source_ref FROM work WHERE kind='note' AND status='done' AND source_ref LIKE '%/.claude/projects/%'")]
    finally:
        conn.close()
    random.Random(seed).shuffle(notes)
    items = []
    for path in notes[: n]:
        text = _ref(path)
        if len(text) < 300:
            continue
        got = []
        for prompt in (GEN, GEN_WHEN):
            try:
                out, _ = llm.chat_json(prompt, f"<note>\n{text[:12000]}\n</note>", _gen_schema(), name="questions",
                                       effort="none", max_tokens=2000)
                got += out.get("questions") or []
            except llm.LLMError:
                continue
        low = text.lower()
        seen_q = set()
        for it in got:
            if it["q"] in seen_q:
                continue
            seen_q.add(it["q"])
            words = [w for w in re.findall(r"[a-z0-9.:]{3,}", it["answer"].lower())]
            if words and sum(w in low for w in words) / len(words) >= 0.6:  # answer really is in the note
                items.append({"q": it["q"], "kind": it["kind"], "answer": it["answer"], "path": path})
    EVAL.mkdir(parents=True, exist_ok=True)
    TW.write_text(json.dumps({"built": db.now_utc(), "items": items}, indent=1))
    return {"items": len(items), "from_notes": min(n, len(notes))}


def refresh_tw_rolling(n: int = 20, days: int = 35, seed: int | None = None) -> dict:
    conn = db.open_db(readonly=True)
    try:
        notes = [r[0] for r in conn.execute(
            "SELECT source_ref FROM work WHERE kind='note' AND status='done'")]
    finally:
        conn.close()
    cutoff = time.time() - days * 86400
    recent = []
    for path in notes:
        p = Path(path) if path.startswith("/") else config.VAULT / path
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if mt >= cutoff:
            recent.append((mt, path))
    if not recent:
        recent = []
        for path in notes:
            p = Path(path) if path.startswith("/") else config.VAULT / path
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            recent.append((mt, path))
        recent.sort(reverse=True)
        recent = recent[:40]
    paths = [path for _, path in recent]
    random.Random(seed).shuffle(paths)
    items = []
    for path in paths[: n]:
        text = _ref(path)
        if len(text) < 300:
            continue
        got = []
        for prompt in (GEN, GEN_WHEN):
            try:
                out, _ = llm.chat_json(prompt, f"<note>\n{text[:12000]}\n</note>", _gen_schema(), name="questions",
                                       effort="none", max_tokens=2000)
                got += out.get("questions") or []
            except llm.LLMError:
                continue
        low = text.lower()
        seen_q = set()
        for it in got:
            if it["q"] in seen_q:
                continue
            seen_q.add(it["q"])
            words = [w for w in re.findall(r"[a-z0-9.:]{3,}", it["answer"].lower())]
            if words and sum(w in low for w in words) / len(words) >= 0.6:  # answer really is in the note
                items.append({"q": it["q"], "kind": it["kind"], "answer": it["answer"], "path": path})
    EVAL.mkdir(parents=True, exist_ok=True)
    TW_ROLLING.write_text(json.dumps({"built": db.now_utc(), "days": days, "items": items}, indent=1))
    return {"items": len(items), "from_notes": min(n, len(paths))}


def maybe_refresh_rolling(max_age_days: int = 30) -> dict:
    if TW_ROLLING.exists():
        try:
            data = json.loads(TW_ROLLING.read_text())
            built = data.get("built")
            if built and (data.get("items") or []):
                from datetime import datetime, timezone
                bt = datetime.fromisoformat(built.replace("Z", "+00:00"))
                if bt.tzinfo is None:
                    bt = bt.replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - bt).total_seconds() / 86400
                if age <= max_age_days:
                    return {"skipped": "fresh"}
        except (OSError, ValueError, TypeError):
            pass
    return refresh_tw_rolling()


def _items(which: str) -> list[dict]:
    out = []
    if which in ("all", "vault200") and Q200.exists():
        for it in json.loads(Q200.read_text()).get("items", []):
            out.append({"set": "vault200", "kind": "fact", "q": it["q"], "path": it["path"]})
    if which in ("all", "tw") and TW.exists():
        for it in json.loads(TW.read_text()).get("items", []):
            out.append({"set": "tw", "kind": it["kind"], "q": it["q"], "path": it["path"]})
    if which in ("all", "tw_rolling") and TW_ROLLING.exists():
        for it in json.loads(TW_ROLLING.read_text()).get("items", []):
            out.append({"set": "tw_rolling", "kind": it["kind"], "q": it["q"], "path": it["path"]})
    return out


def run(which: str = "all", limit: int = 0, workers: int = 2, learned_only: bool = False) -> dict:
    items = _items(which)
    learned = set()
    conn = db.open_db(readonly=True)
    try:
        for (p,) in conn.execute("SELECT source_ref FROM work WHERE kind='note' AND status='done'"):
            learned.add(p)
    finally:
        conn.close()
    if learned_only:  # only questions whose source note the brain has already learned (fair today)
        items = [it for it in items
                 if (it["path"] if it["path"].startswith("/") else str(config.VAULT / it["path"])) in learned]
    if limit:
        items = items[:limit]

    def one(it):
        ref = _ref(it["path"])
        cv, cb = ctx_vault(it["q"]), ctx_brain(it["q"])
        res = dict(it)
        res["vault"] = judge(it["q"], ref, cv)
        res["brain"] = judge(it["q"], ref, cb)
        res["both"] = res["vault"] or res["brain"] or judge(it["q"], ref, cv + "\n\n" + cb)
        abs_path = it["path"] if it["path"].startswith("/") else str(config.VAULT / it["path"])
        res["learned"] = abs_path in learned
        return res

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, items))
    summary: dict = {"at": db.now_utc(), "n": len(results), "minutes": round((time.time() - t0) / 60, 1)}
    groups: dict[str, list] = {}
    for r in results:
        for key in (r["set"], f"{r['set']}/{r['kind']}", f"{r['set']}/learned" if r["learned"] else None):
            if key:
                groups.setdefault(key, []).append(r)
    for key, rs in sorted(groups.items()):
        summary[key] = {"n": len(rs), **{s: round(100 * sum(r[s] for r in rs) / len(rs), 1)
                                          for s in ("vault", "brain", "both")}}
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "last.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    with open(EVAL / "history.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="brain eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-tw"); p.add_argument("--n", type=int, default=40)
    p = sub.add_parser("refresh-tw"); p.add_argument("--n", type=int, default=20); p.add_argument("--days", type=int, default=35)
    p = sub.add_parser("run"); p.add_argument("--set", default="all"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--learned-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build-tw":
        print(json.dumps(build_tw(a.n)))
    elif a.cmd == "refresh-tw":
        print(json.dumps(refresh_tw_rolling(a.n, a.days)))
    else:
        print(json.dumps(run(a.set, a.limit, a.workers, a.learned_only), indent=1))
    return 0