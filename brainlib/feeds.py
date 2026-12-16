from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from . import config, db, loops, redact

_DEADLINE_RE = re.compile(r"^\s*-\s*(\d{4}-\d{2}-\d{2})\s*[:—–-]\s*(.+?)\s*$")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_ICS_DTSTART_RE = re.compile(r"^DTSTART[^:]*:(\d{8})")
_ICS_SUMMARY_RE = re.compile(r"^SUMMARY:(.+)$")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n?", re.DOTALL)


def _strip_frontmatter(text: str) -> str:
    return _FRONTMATTER_RE.sub("", text, count=1)


def _parse_deadlines_md(path: Path) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    if not path.is_file():
        return out
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        m = _DEADLINE_RE.match(line)
        if not m:
            continue
        try:
            d = date.fromisoformat(m.group(1))
        except ValueError:
            continue
        title = m.group(2).strip()
        if title:
            out.append((d, title))
    return out


def _parse_ics(path: Path) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    dtstart: date | None = None
    summary: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line == "BEGIN:VEVENT":
            dtstart, summary = None, None
            continue
        if line == "END:VEVENT":
            if dtstart and summary:
                out.append((dtstart, summary))
            dtstart, summary = None, None
            continue
        m = _ICS_DTSTART_RE.match(line)
        if m and dtstart is None:
            try:
                dtstart = datetime.strptime(m.group(1), "%Y%m%d").date()
            except ValueError:
                pass
            continue
        m = _ICS_SUMMARY_RE.match(line)
        if m and summary is None:
            summary = m.group(1).strip()
    return out


def _parse_vacation_notes(directory: Path) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    if not directory.is_dir():
        return out
    for path in sorted(directory.glob("vacation-*.md")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "status: archived" in text.lower() or "archived: true" in text.lower():
            continue
        body = _strip_frontmatter(text)
        m = _DATE_RE.search(body)
        if not m:
            m = _DATE_RE.search(path.stem)
        if not m:
            continue
        try:
            d = date.fromisoformat(m.group(1))
        except ValueError:
            continue
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
        out.append((d, title))
    return out


def sync_deadlines(conn) -> dict:
    today_raw = db.today_local()
    today = date.fromisoformat(today_raw[:10]) if isinstance(today_raw, str) else (
        today_raw.date() if isinstance(today_raw, datetime) else today_raw
    )
    parsed = 0
    synced = 0
    ics_files = 0

    items: list[tuple[date, str]] = []
    items.extend(_parse_deadlines_md(config.VAULT / "wiki/personal/deadlines.md"))

    cal_dir = config.HOME / ".local/share/calendar"
    if cal_dir.is_dir():
        for ics in sorted(cal_dir.glob("*.ics")):
            ics_files += 1
            items.extend(_parse_ics(ics))

    items.extend(_parse_vacation_notes(config.VAULT / "wiki/personal"))
    parsed = len(items)

    for d, title in items:
        days_left = (d - today).days
        if days_left < -1 or days_left > 90:
            continue
        try:
            loops.add(
                conn,
                title=title,
                topic="you",
                due_date=d.isoformat(),
                priority=1 if days_left <= 14 else 2,
                source_ref="feed:deadlines",
            )
            synced += 1
        except Exception:
            continue

    return {"parsed": parsed, "synced": synced, "ics_files": ics_files}


def _git_commit_count(repo: Path, days: int) -> list[str]:
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "log",
                f"--since={days} days ago",
                "--no-merges",
                "--pretty=format:%ad|%h|%s",
                "--date=short",
                "-n",
                "10",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [ln for ln in proc.stdout.splitlines() if ln.strip()]


def _iter_repos(root: Path) -> list[Path]:
    repos: list[Path] = []
    if not root.is_dir():
        return repos
    try:
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if (child / "ARCHIVED.md").exists():
                continue
            if (child / ".git").exists():
                repos.append(child)
    except OSError:
        pass
    return repos


def _ensure_memory_hub_link() -> None:
    hub = config.VAULT / "memories" / "memory-hub.md"
    link = "- [[weekly-git-milestones|Weekly Git Milestones]]"
    try:
        if hub.is_file():
            text = hub.read_text(encoding="utf-8", errors="replace")
            if "weekly-git-milestones" in text:
                return
            if not text.endswith("\n"):
                text += "\n"
            text += link + "\n"
            hub.write_text(text, encoding="utf-8")
        else:
            hub.parent.mkdir(parents=True, exist_ok=True)
            hub.write_text("# Memory Hub\n\n" + link + "\n", encoding="utf-8")
    except OSError:
        pass


def sync_git_milestones(days: int = 7, write_note: bool = True) -> dict:
    roots = [config.HOME / "Documents/projects", config.HOME / "scripts"]
    results: list[tuple[str, list[str]]] = []
    for root in roots:
        for repo in _iter_repos(root):
            commits = _git_commit_count(repo, days)
            if commits:
                results.append((repo.name, commits))

    results.sort(key=lambda r: len(r[1]), reverse=True)
    top = results[:15]
    total_commits = sum(len(c) for _, c in top)
    repos_active = len(top)

    note_written = False
    if write_note and repos_active:
        today = db.today_local()
        lines = [
            "---",
            'title: "Weekly Git Milestones"',
            "tags: [memory, git-milestones]",
            f"updated: {today}",
            f"generated: {today}",
            f"window_days: {days}",
            "---",
            "",
            f"# Git Milestones (last {days} days)",
            "",
            f"Active repos: {repos_active} · Commits: {total_commits}",
            "",
        ]
        for name, commits in top:
            lines.append(f"## {name} ({len(commits)})")
            for entry in commits:
                parts = entry.split("|", 2)
                if len(parts) == 3:
                    subject = redact.redact(parts[2])[0]
                    lines.append(f"- {parts[0]} `{parts[1]}` {subject}")
                else:
                    lines.append(f"- {redact.redact(entry)[0]}")
            lines.append("")
        try:
            target = config.VAULT / "memories/weekly-git-milestones.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines), encoding="utf-8")
            note_written = True
            _ensure_memory_hub_link()
        except OSError:
            note_written = False

    return {
        "repos_active": repos_active,
        "total_commits": total_commits,
        "note_written": note_written,
    }


def _h2c_escape(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _h2c_render(entries: list[dict]) -> str:
    today = db.today_local()
    recent = entries[-50:]
    lines = [
        "---",
        'title: "Bambu Lab H2C — Print Log"',
        "tags: [hardware, h2c-print-log]",
        f"updated: {today}",
        f"total_entries: {len(entries)}",
        "---",
        "",
        "# Bambu Lab H2C — Print Log",
        "",
        "Hub: [[bambu-h2c|Bambu Lab H2C]]",
        "",
        f"Total prints logged: {len(entries)} (showing last {len(recent)})",
        "",
        "| Date | State | % | Duration (min) | Plate | Filaments | HMS | Visual Checks | Alerts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in recent:
        raw_ts = e.get("ts", "")
        if isinstance(raw_ts, (int, float)) or (isinstance(raw_ts, str) and re.match(r"^\d+(?:\.\d+)?$", raw_ts.strip())):
            try:
                raw_ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(raw_ts)))
            except (ValueError, OSError, OverflowError):
                pass
        ts = _h2c_escape(raw_ts)
        state = _h2c_escape(e.get("state", ""))
        mc = _h2c_escape(e.get("mc_percent", ""))
        dur = _h2c_escape(e.get("duration_min", ""))
        plate = _h2c_escape(e.get("plate", ""))
        filaments = e.get("filaments", "")
        if isinstance(filaments, (list, tuple)):
            filaments = ", ".join(str(x) for x in filaments)
        filaments = _h2c_escape(filaments)
        hms = _h2c_escape(e.get("hms_count", ""))
        visual = e.get("visual_checks", "")
        if isinstance(visual, (list, tuple)):
            visual = ", ".join(str(x) for x in visual)
        visual = _h2c_escape(visual)
        alerted = e.get("alerted_kinds", "")
        if isinstance(alerted, (list, tuple)):
            alerted = ", ".join(str(x) for x in alerted)
        alerted = _h2c_escape(alerted)
        lines.append(
            f"| {ts} | {state} | {mc} | {dur} | {plate} | {filaments} | {hms} | {visual} | {alerted} |"
        )
    lines.append("")
    return redact.redact("\n".join(lines))[0]


def sync_h2c_prints(conn=None) -> dict:
    log_path = config.HOME / ".local/state/h2c-watch/print-log.jsonl"
    entries: list[dict] = []
    if log_path.is_file():
        try:
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    entries.append(obj)
        except OSError:
            entries = []

    note_written = False
    if entries:
        try:
            target = config.VAULT / "wiki/hardware/h2c-print-log.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".md.tmp")
            tmp.write_text(_h2c_render(entries), encoding="utf-8")
            tmp.replace(target)
            note_written = True
        except OSError:
            note_written = False

    return {"entries": len(entries), "note_written": note_written}


def sync_all(conn, git_days: int = 7) -> dict:
    out: dict = {}
    try:
        out["deadlines"] = sync_deadlines(conn)
    except Exception as exc:
        out["deadlines"] = {"error": str(exc)}
    try:
        out["git_milestones"] = sync_git_milestones(days=git_days)
    except Exception as exc:
        out["git_milestones"] = {"error": str(exc)}
    try:
        out["h2c_prints"] = sync_h2c_prints(conn)
    except Exception as exc:
        out["h2c_prints"] = {"error": str(exc)}
    return out