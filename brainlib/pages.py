"""Obsidian pages generated from facts — and the owner's edits on them flow back in first.

Inside the brain block of a topic page:
  • change a fact line's words  -> correction (old wording kept as history, owner wins)
  • change "since YYYY-MM-DD"    -> the fact's start date is fixed
  • delete a fact line           -> fact retired (never surfaces; nothing is deleted)
  • add a "- " line under Now    -> new fact from the owner
Everything under "## My notes" is never touched. Summary sections outside the block are rebuilt.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from . import config, db, edits
from .redact import has_secret

log = logging.getLogger("brain")
BEGIN = "<!-- brain:begin -->"
END = "<!-- brain:end -->"
MY_NOTES = "## My notes"
_LINE = re.compile(r"^- (?P<text>.*?)\s*(?:_\((?P<meta>[^)]*)\)_)?\s*\^(?P<id>f[0-9a-f]{8})\s*$")
_SINCE = re.compile(r"since (\d{4}-\d{2}-\d{2})")
MAX_REMOVALS = 0.2  # more than this share of a page's facts vanishing at once = probably an accident


def page_path(topic: str) -> Path:
    return config.PAGES_DIR / f"brain-{topic}.md"


def _block(text: str) -> str | None:
    i, j = text.find(BEGIN), text.find(END)
    if i < 0 or j < 0 or j < i:
        return None
    return text[i + len(BEGIN): j]


def _my_notes(text: str) -> str:
    i = text.find(MY_NOTES)
    return text[i + len(MY_NOTES):].strip("\n") if i >= 0 else ""


def _plain(s: str) -> str:
    s = re.sub(r"~~(.*?)~~", r"\1", s)
    s = s.replace("**", "").replace("__", "")
    return " ".join(s.split()).strip()


def _parse(block: str) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """({fact id: (text, meta)}, [new unanchored fact lines under ## Now])."""
    ids: dict[str, tuple[str, str]] = {}
    new: list[str] = []
    section = ""
    for raw in block.splitlines():
        line = raw.rstrip()
        if line.startswith("## "):
            section = line[3:].strip().lower()
            continue
        m = _LINE.match(line)
        if m:
            ids[m.group("id")] = (_plain(m.group("text")), m.group("meta") or "")
        elif line.startswith("- ") and section.startswith("now") and len(line) > 8:
            new.append(_plain(line[2:]))
    return ids, new


def import_edits(conn, path: Path, topic: str) -> dict:
    if not path.exists():
        return {}
    text = path.read_text(errors="replace")
    rec = conn.execute("SELECT block FROM pages WHERE path = ?", (str(path),)).fetchone()
    block = _block(text)
    if rec is None or block is None or block == rec["block"]:
        return {}
    old, _ = _parse(rec["block"])
    cur, new = _parse(block)
    out = {"corrected": 0, "dated": 0, "retired": 0, "added": 0, "held": 0}
    removed = [fid for fid in old if fid not in cur]
    if removed and len(removed) > max(3, MAX_REMOVALS * len(old)):
        out["held"] = len(removed)
        log.warning("pages: %s lost %d of %d fact lines at once — not retiring (looks accidental)",
                    path.name, len(removed), len(old))
        removed = []
    for fid in removed:
        f = conn.execute("SELECT status FROM facts WHERE id = ?", (fid,)).fetchone()
        if f and f["status"] != "retired":
            edits.forget(fid, reason="line deleted on Obsidian page", who="owner")
            out["retired"] += 1
    for fid, (txt, meta) in cur.items():
        if fid not in old:
            continue
        o_txt, o_meta = old[fid]
        f = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
        if f is None:
            continue
        if txt and _plain(txt) != _plain(o_txt):
            if has_secret(txt):
                log.warning("pages: refused an edit on %s that looks like a secret", fid)
                continue
            edits.correct(fid, txt, who="owner")
            out["corrected"] += 1
            continue
        a, b = _SINCE.search(meta or ""), _SINCE.search(o_meta or "")
        if a and (not b or a.group(1) != b.group(1)):
            conn.execute("UPDATE facts SET valid_from=?, pinned=1, updated_at=? WHERE id=?",
                         (a.group(1), db.now_utc(), fid))
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (fid, db.now_utc(), "user_edit", json.dumps({"valid_from": a.group(1)})))
            db.bump_generation(conn)
            conn.commit()
            out["dated"] += 1
    for txt in new:
        if has_secret(txt):
            continue
        edits.remember(txt, topic=topic, who="owner")
        out["added"] += 1
    _settle_disputes(conn)
    return {k: v for k, v in out.items() if v}


def _settle_disputes(conn) -> None:
    """A disputed fact whose every rival is gone (retired/superseded) is simply true again."""
    for (fid,) in conn.execute("SELECT id FROM facts WHERE status = 'disputed'").fetchall():
        rivals = set()
        for (d,) in conn.execute("SELECT detail FROM events WHERE event = 'disputed' AND fact_id = ?", (fid,)):
            try:
                rivals.add(json.loads(d).get("with"))
            except (ValueError, AttributeError):
                pass
        for (other,) in conn.execute("SELECT fact_id FROM events WHERE event = 'disputed' AND detail LIKE ?",
                                     (f'%"with": "{fid}"%',)):
            rivals.add(other)
        rivals.discard(None)
        alive = [r for r in rivals if conn.execute(
            "SELECT 1 FROM facts WHERE id = ? AND status IN ('active', 'disputed')", (r,)).fetchone()]
        if rivals and not alive:
            conn.execute("UPDATE facts SET status = 'active', updated_at = ? WHERE id = ?", (db.now_utc(), fid))
    conn.commit()


# ---- rendering ---------------------------------------------------------------------------------
_WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def _md(text: str) -> str:
    """Fact text is shown, never executed: flatten [[links]] (dead links + lint) and the brain block markers."""
    text = _WIKILINK.sub(lambda m: m.group(2) or m.group(1), text or "")
    text = text.replace("<!--", "‹!--").replace("-->", "--›")
    return " ".join(text.split())


def _since(f) -> str:
    return (f["valid_from"] or "")[:10] or db.local_date(f["first_seen"])


def _fact_line(f, history: bool = False) -> str:
    src = f"{f['n_sources']} source{'s' if f['n_sources'] != 1 else ''}"
    if history:
        span = f"{_since(f)} → {f['valid_to'] or '?'}"
        how = {"refined": "reworded", "corrected": "corrected by you", "ended": "ended"}.get(f["relation"] or "", "")
        meta = " · ".join(x for x in (span, how, src) if x)
        return f"- ~~{_md(f['statement'])}~~ _({meta})_ ^{f['id']}"
    pin = " · 📌 yours" if f["pinned"] else ""
    return f"- {_md(f['statement'])} _(since {_since(f)} · {src}{pin})_ ^{f['id']}"


def _frontmatter(title: str, path: Path, tags: list[str]) -> str:
    created = db.today_local()
    if path.exists():
        m = re.search(r"^created:\s*(\S+)", path.read_text(errors="replace")[:600], re.M)
        if m:
            created = m.group(1)
    return (f"---\ntitle: \"{title}\"\ntags: [{', '.join(tags)}]\ntype: wiki\nstatus: active\n"
            f"created: {created}\nupdated: {db.today_local()}\ngenerated_by: brain\n---\n")


def render_topic(conn, topic: str) -> tuple[str, str, list[str]]:
    """(full page text, block text, fact ids in block)."""
    title = config.TOPIC_TITLES.get(topic, topic)
    path = page_path(topic)
    facts = conn.execute("SELECT * FROM facts WHERE topic = ? AND status <> 'retired'", (topic,)).fetchall()
    by_status = defaultdict(list)
    for f in facts:
        by_status[f["status"]].append(f)
    now, ids = by_status["active"], []
    # Cap rendered active facts on massive topics so brain-*.md stays <400 KB (vault-cr MAX_FILE_CHARS);
    # core personal/money topics stay uncapped; omitted older active facts remain live in brain.db + `brain recall`.
    import os  # noqa: PLC0415
    max_active = int(os.environ.get("BRAIN_PAGE_MAX_ACTIVE", "900"))
    omitted_active = 0
    if max_active > 0 and topic not in ("you", "people", "career", "money", "miners") and len(now) > max_active:
        now = sorted(now, key=lambda x: (1 if x["pinned"] else 0, (x["activation"] or -9.0), _since(x)), reverse=True)[:max_active]
        omitted_active = len(by_status["active"]) - len(now)
    groups: dict[str, list] = defaultdict(list)
    for f in now:
        groups[f["subject"]].append(f)
    order = sorted(groups, key=lambda s: (-max((x["activation"] or -9) for x in groups[s]), s.lower()))
    try:
        gists = {r["subject"].strip().lower(): r for r in conn.execute("SELECT subject, text, as_of FROM digests WHERE text <> ''")}
    except Exception:  # noqa: BLE001 — older DB without the table
        gists = {}
    b = ["", "## Now", ""]
    if omitted_active > 0:
        b.append(f"_Showing top {len(now)} of {len(by_status['active'])} active facts by activation/recency "
                 f"({omitted_active} older active facts stay live in `brain.db` — query with `brain recall` or edit via `brain correct`/`forget`)._\n")
    if topic == "you":
        b.insert(2, "_What you've said about yourself and how you like things. Only things you said or wrote "
                    "down — never guesses._\n")
    for s in order:
        b.append(f"### {_md(s)}")
        g = gists.get(s.strip().lower())
        if g:  # the gist: generated, not editable (edit the facts below; it is rebuilt when they change)
            b.append(f"_{_md(g['text'])}_ ◆ gist as of {g['as_of']}")
            b.append("")
        for f in sorted(groups[s], key=lambda x: _since(x), reverse=True):
            b.append(_fact_line(f))
            ids.append(f["id"])
        b.append("")
    if not now:
        b.append("_(nothing yet)_\n")
    if by_status["disputed"]:
        b += ["## Disputed — needs you", "_Two sources disagree. Delete the wrong line; the other becomes true._", ""]
        for f in sorted(by_status["disputed"], key=lambda x: x["subject"].lower()):
            b.append(_fact_line(f))
            ids.append(f["id"])
        b.append("")
    if by_status["dormant"]:
        b += ["## Faded", "_Not mentioned or recalled for months, so they no longer surface on their own. "
                         "Still searchable; a new mention revives them._", ""]
        for f in sorted(by_status["dormant"], key=lambda x: _since(x), reverse=True)[:150]:
            b.append(_fact_line(f))
            ids.append(f["id"])
        b.append("")
    hist = sorted(by_status["superseded"], key=lambda x: (x["valid_to"] or _since(x)), reverse=True)[:150]
    if hist:
        b += ["## History", "_Facts that changed. Newest change first._", ""]
        for f in hist:
            b.append(_fact_line(f, history=True))
            ids.append(f["id"])
        b.append("")
    block = "\n".join(b) + "\n"

    changed = conn.execute(
        """SELECT o.subject, o.statement AS was, n.statement AS now, o.valid_to, n.id FROM facts o
           JOIN facts n ON n.id = o.superseded_by
           WHERE o.topic = ? AND o.relation = 'changed' AND o.updated_at >= datetime('now', '-14 days')
           ORDER BY o.updated_at DESC LIMIT 12""", (topic,)).fetchall()
    count_note = (f"showing {len(now)} of {len(by_status['active'])} current facts"
                  if omitted_active > 0 else f"from {len(now)} current facts")
    head = [_frontmatter(f"Brain — {title}", path, ["brain", "memory", "generated", topic]),
            f"# {title}", "",
            f"> Brain page, rebuilt every night ({count_note}). **You can edit it:** change a "
            "fact's words to correct it, change its *since* date, delete a fact line to retire it, or add a "
            "`- ` line under **Now** to teach a new fact. Your edits win at the next sleep. Write anything "
            "else under **My notes** — never touched. Hub: [[brain-index|Brain]]", ""]
    if changed:
        head += ["## Changed lately", ""]
        for c in changed:
            head.append(f"- {c['valid_to'] or ''} · **{_md(c['subject'])}** — was: {_md(c['was'])} → now: {_md(c['now'])}")
        head.append("")
    old = path.read_text(errors="replace") if path.exists() else ""
    tail = ["", MY_NOTES, "", _my_notes(old)]
    page = "\n".join(head) + BEGIN + block + END + "\n" + "\n".join(tail).rstrip() + "\n"
    return page, block, ids


def render_index(conn, stats: dict) -> str:
    path = config.PAGES_DIR / "brain-index.md"
    q = lambda s, *p: conn.execute(s, p).fetchall()  # noqa: E731
    counts = dict(q("SELECT status, COUNT(*) FROM facts GROUP BY status"))
    rows = []
    for topic in config.TOPICS:
        n = q("SELECT COUNT(*) FROM facts WHERE topic=? AND status='active'", topic)[0][0]
        wk = q("SELECT COUNT(*) FROM facts WHERE topic=? AND recorded_at >= datetime('now','-7 days')", topic)[0][0]
        if n or wk:
            rows.append(f"- [[brain-{topic}|{config.TOPIC_TITLES[topic]}]] — {n} current · {wk} new this week")
    disputed = q("SELECT id, topic, subject, statement FROM facts WHERE status='disputed' AND (last_seen >= "
                 "strftime('%Y-%m-%dT%H:%M:%SZ','now','-30 days') OR topic IN ('you','people','career','projects',"
                 "'security','money')) ORDER BY topic LIMIT 25")
    older_disputes = q("SELECT COUNT(*) FROM facts WHERE status='disputed'")[0][0] - len(disputed)
    dreams = q("SELECT a, b, insight, so_what, created_at FROM links "
               "WHERE origin='dream' AND COALESCE(status, 'open') <> 'dismissed' ORDER BY id DESC LIMIT 3")
    last_sleep = q("SELECT ended_at, stats FROM runs WHERE kind='sleep' ORDER BY id DESC LIMIT 1")
    lines = [_frontmatter("Brain", path, ["brain", "memory", "hub", "generated"]),
             "# Brain", "",
             "> One memory for every agent (Claude Code, Codex, Antigravity, Hermes, Grok) and you. Facts carry dates, sources and "
             "history; nothing is deleted. Rebuilt every night by `brain sleep`. How it works: "
             "[[brain-system|Brain — system]] · in plain English: [[brain-explained]] · second brain: [[second-brain]]", "",
             f"**Holds:** {counts.get('active', 0)} current facts · {counts.get('superseded', 0)} changed (history) · "
             f"{counts.get('dormant', 0)} faded · {counts.get('disputed', 0)} disputed · "
             f"{q('SELECT COUNT(*) FROM episodes')[0][0]} conversations "
             f"({q('SELECT COUNT(*) FROM turns')[0][0]} messages, every word kept).", ""]
    if last_sleep:
        lines += [f"**Last sleep:** {db.local_stamp(last_sleep[0][0])}", ""]
    lines += ["## Topics", "", *rows, "",
              "Also: [[brain-timeline|Timeline]] · [[brain-dreams|Dreams]] · [[brain-gaps|Gaps]]", ""]
    lines += ["## Needs you", ""]
    if disputed:
        lines.append("_Sources disagree. Open the page and delete the wrong line._")
        for d in disputed:
            lines.append(f"- [[brain-{d['topic']}|{config.TOPIC_TITLES.get(d['topic'], d['topic'])}]] · "
                         f"**{_md(d['subject'])}** — {_md(d['statement'])}")
    else:
        lines.append("_Nothing recent disputed._")
    if older_disputes > 0:
        lines.append(f"_{older_disputes} older disagreements (stack history) wait on their topic pages under "
                     "**Disputed**; the nightly reality check settles stack ones against CURRENT._")
    hist = config.STATE / "eval" / "history.jsonl"
    if hist.exists():
        latest: dict[str, tuple[str, dict]] = {}
        for ln in hist.read_text().splitlines():
            try:
                summ = json.loads(ln)
            except ValueError:
                continue
            for key, v in summ.items():
                if isinstance(v, dict) and "brain" in v:
                    latest[key] = (summ["at"], v)
        shown = [k for k in ("tw", "tw/when", "tw/why", "vault200/learned", "vault200") if k in latest]
        if shown:
            lines += ["", "## Scoreboard", "",
                      "_Same questions, same judge. vault = its top-3 hits opened (agent spends tool calls); brain = "
                      "the block agents get with no tool calls; both = what agents see now. tw = time/why questions "
                      "from notes the brain has learned; vault200 = the vault's own 200-question test._", ""]
            for key in shown:
                at, v = latest[key]
                lines.append(f"- **{key}** (n={v['n']}, {db.local_date(at)}): vault {v['vault']}% · "
                             f"brain {v['brain']}% · both {v['both']}%")
    lines += ["", "## Latest dreams", ""]
    if dreams:
        for d in dreams:
            lines.append(f"- {db.local_date(d['created_at'])}: {_md(d['insight'])}" + (f" — **so what:** {_md(d['so_what'])}"
                                                                                      if d["so_what"] else ""))
    else:
        lines.append("_No dreams yet._")
    lines += ["", "## Ask it", "", "```", "brain recall \"what model serves chat?\"", "brain when \"chat model\"",
              "brain why \"we left GLM\"", "brain episodes \"exact words I said\"", "```", ""]
    return "\n".join(lines)


def render_timeline(conn) -> str:
    path = config.PAGES_DIR / "brain-timeline.md"
    rows = conn.execute(
        """SELECT * FROM facts WHERE kind IN ('event', 'decision') AND status <> 'retired'
           AND COALESCE(valid_from, substr(first_seen, 1, 10)) >= date('now', '-150 days')
           ORDER BY COALESCE(valid_from, substr(first_seen, 1, 10)) DESC, first_seen DESC LIMIT 600""").fetchall()
    lines = [_frontmatter("Brain — Timeline", path, ["brain", "memory", "timeline", "generated"]),
             "# Timeline", "", "> Events and decisions, newest first (last ~5 months). Generated; edit facts on "
             "their topic pages. Hub: [[brain-index|Brain]]", ""]
    month = ""
    for f in rows:
        d = _since(f)
        if d[:7] != month:
            month = d[:7]
            lines += ["", f"## {month}", ""]
        icon = "🧭" if f["kind"] == "decision" else "•"
        lines.append(f"- {d} {icon} [[brain-{f['topic']}|{f['topic']}]] {_md(f['statement'])}")
    return "\n".join(lines) + "\n"


def render_dreams(conn) -> str:
    path = config.PAGES_DIR / "brain-dreams.md"
    rows = conn.execute(
        "SELECT * FROM links WHERE origin = 'dream' AND COALESCE(status, 'open') <> 'dismissed' "
        "ORDER BY id DESC LIMIT 200"
    ).fetchall()
    lines = [_frontmatter("Brain — Dreams", path, ["brain", "memory", "dreams", "generated"]),
             "# Dreams", "", "> Each night the brain looks for a connection between things you know that you "
             "haven't connected yet. At most two a night, verified before saving. Hub: [[brain-index|Brain]]", ""]
    for r in rows:
        fa = conn.execute("SELECT topic, statement FROM facts WHERE id = ?", (r["a"],)).fetchone()
        fb = conn.execute("SELECT topic, statement FROM facts WHERE id = ?", (r["b"],)).fetchone()
        st = r["status"] if "status" in r.keys() and r["status"] else "open"
        lines += [f"## {db.local_date(r['created_at'])} — {r['relation'] or 'connection'} `#{r['id']} · {st}`", "",
                  f"{_md(r['insight'])}", ""]
        if r["so_what"]:
            lines += [f"**So what:** {_md(r['so_what'])}", ""]
        for f, fid in ((fa, r["a"]), (fb, r["b"])):
            if f:
                lines.append(f"- [[brain-{f['topic']}|{f['topic']}]] {_md(f['statement'])} `{fid}`")
        lines.append("")
    if not rows:
        lines.append("_No dreams yet._")
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str, dry: bool) -> bool:
    bad = has_secret(text)
    if bad:
        # never let a secret reach the vault: drop offending lines
        keep = [ln for ln in text.splitlines() if not has_secret(ln)]
        log.warning("pages: dropped %d line(s) from %s matching %s", len(text.splitlines()) - len(keep),
                    path.name, bad)
        text = "\n".join(keep) + "\n"
    if path.exists() and path.read_text(errors="replace") == text:
        return False
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(text)
        tmp.replace(path)
    return True


def import_all(conn) -> dict:
    """Owner edits on every topic page -> memory. Runs before consolidation so the owner wins."""
    out = {}
    for topic in config.TOPICS:
        try:
            res = import_edits(conn, page_path(topic), topic)
        except Exception as e:  # noqa: BLE001 — one bad page must not block the others
            log.error("pages: import from %s failed: %s", page_path(topic).name, e)
            res = {"error": str(e)}
        if res:
            out[topic] = res
    return out


def run(dry: bool = False) -> dict:
    conn = db.open_db()
    out = {"imported": import_all(conn), "written": []}
    # Every run, not only when a page was hand-edited: a rival retired or corrected from the CLI (or by an agent)
    # must also let the survivor go back to active, or it stays in the morning paper's dispute count forever.
    if not dry:
        _settle_disputes(conn)
    for topic in config.TOPICS:
        n = conn.execute("SELECT COUNT(*) FROM facts WHERE topic = ? AND status <> 'retired'", (topic,)).fetchone()[0]
        path = page_path(topic)
        if not n and not path.exists():
            continue
        page, block, ids = render_topic(conn, topic)
        if _write(path, page, dry):
            out["written"].append(path.name)
        if not dry:
            conn.execute("INSERT INTO pages(path, block_sha, block, ids, written_at) VALUES (?,?,?,?,?) "
                         "ON CONFLICT(path) DO UPDATE SET block=excluded.block, ids=excluded.ids, "
                         "written_at=excluded.written_at", (str(path), "", block, json.dumps(ids), db.now_utc()))
    for name, text in (("brain-index.md", render_index(conn, {})), ("brain-timeline.md", render_timeline(conn)),
                       ("brain-dreams.md", render_dreams(conn))):
        if _write(config.PAGES_DIR / name, text, dry):
            out["written"].append(name)
    conn.commit()
    return out
