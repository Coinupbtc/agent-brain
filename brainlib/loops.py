from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timedelta, timezone

from . import db

STATUSES = ("open", "waiting", "done", "parked")

_DUE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_WAITING_RE = re.compile(
    r"(?:waiting on|blocked (?:on|by)|blocker:?)\s+([^.;,]{3,80})",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^(?:are you|did you|what|why|how|can we|should we|do you|is it|would you)\b",
    re.IGNORECASE,
)
_VAGUE_RE = re.compile(
    r"(?:maybe one day|someday|might try|could explore|idea to|would be cool|brainstorm)",
    re.IGNORECASE,
)
_PAST_NARRATIVE_RE = re.compile(
    r"^(?:on 20\d{2}-|before 20\d{2}-|as of 20\d{2}-|in (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec))|"
    r"\b(?:was fixed|was resolved|was approved|was downgraded|was completed|was archived|was retired|gave up)\b",
    re.IGNORECASE,
)
_COMMITMENT_RE = re.compile(
    r"(?:blocker|needs to|must |waiting on|blocked on|blocked by|follow up|deadline|"
    r"payment rail|next step|to do|todo|pending|scheduled for|plans to|planned to)",
    re.IGNORECASE,
)
_COMPLETION_RE = re.compile(
    r"(?:completed|finished|shipped|deployed live|resolved|fixed|gave up|cancelled|archived|now live)",
    re.IGNORECASE,
)


def _parse_iso(value: str | None) -> date | None:
    if not value or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _extract_due(statement: str, valid_to: str | None, today: str) -> str | None:
    today_d = _parse_iso(today)
    if today_d is None:
        today_d = date.today()

    candidates: list[str] = []
    if valid_to and len(valid_to) >= 10:
        candidates.append(valid_to[:10])
    candidates.extend(_DUE_RE.findall(statement or ""))

    for raw in candidates:
        parsed = _parse_iso(raw)
        if parsed is None:
            continue
        delta = (parsed - today_d).days
        if 0 <= delta <= 365:
            return parsed.isoformat()
    return None


def _extract_waiting(statement: str) -> str:
    match = _WAITING_RE.search(statement or "")
    if not match:
        return ""
    return match.group(1).strip()


def _is_commitment(statement: str, valid_to: str | None, today: str) -> bool:
    text = (statement or "").strip()
    if not text:
        return False
    if text.endswith("?"):
        return False
    if _QUESTION_START_RE.match(text):
        return False
    if _VAGUE_RE.search(text) or _PAST_NARRATIVE_RE.search(text):
        return False

    today_d = _parse_iso(today) or date.today()
    due = _extract_due(text, valid_to, today)
    if due:
        due_d = _parse_iso(due)
        if due_d is not None:
            delta = (due_d - today_d).days
            if 0 <= delta <= 180:
                return True

    return bool(_COMMITMENT_RE.search(text))


def _loop_id(key: str) -> str:
    return "l" + hashlib.sha1(key.encode()).hexdigest()[:9]


def _row_to_dict(row) -> dict:
    return dict(row)


def add(
    conn,
    title: str,
    topic: str = "ops",
    due_date: str | None = None,
    waiting_on: str = "",
    priority: int = 2,
    fact_id: str | None = None,
    source_ref: str = "manual",
) -> dict:
    now = db.now_utc()
    loop_id = _loop_id(f"{topic}|{title}|{fact_id or ''}")
    existing = conn.execute(
        "SELECT * FROM open_loops WHERE id = ?", (loop_id,)
    ).fetchone()

    if existing is not None:
        existing_dict = _row_to_dict(existing)
        if existing_dict.get("status") in ("done", "parked") and source_ref != "manual":
            return existing_dict
        conn.execute(
            """
            UPDATE open_loops
               SET topic = ?, title = ?, status = CASE WHEN ? = 'manual' THEN 'open' ELSE status END,
                   due_date = ?, waiting_on = ?, priority = ?, updated_at = ?,
                   closed_at = CASE WHEN ? = 'manual' THEN NULL ELSE closed_at END,
                   source_ref = ?, fact_id = COALESCE(?, fact_id)
             WHERE id = ?
            """,
            (
                topic,
                title,
                source_ref,
                due_date,
                waiting_on,
                priority,
                now,
                source_ref,
                source_ref,
                fact_id,
                loop_id,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO open_loops
                (id, fact_id, topic, title, status, due_date, waiting_on,
                 priority, created_at, updated_at, closed_at, source_ref)
            VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                loop_id,
                fact_id,
                topic,
                title,
                due_date,
                waiting_on,
                priority,
                now,
                now,
                source_ref,
            ),
        )
    conn.commit()
    row = conn.execute("SELECT * FROM open_loops WHERE id = ?", (loop_id,)).fetchone()
    return _row_to_dict(row)


def set_status(conn, loop_id: str, status: str) -> bool:
    if status not in STATUSES:
        raise ValueError(f"invalid status: {status!r}")
    now = db.now_utc()
    closed_at = now if status in ("done", "parked") else None
    cur = conn.execute(
        """
        UPDATE open_loops
           SET status = ?, updated_at = ?, closed_at = ?
         WHERE id = ?
        """,
        (status, now, closed_at, loop_id),
    )
    conn.commit()
    return cur.rowcount > 0


def sync_from_facts(conn, days: int = 21, park_after_days: int = 45) -> dict:
    now = db.now_utc()
    today = db.today_local()
    today_d = _parse_iso(today) or date.today()
    cutoff = f"-{days} days"

    facts = conn.execute(
        """
        SELECT id, topic, kind, subject, statement, valid_to, last_seen, first_seen, status
          FROM facts
         WHERE kind = 'plan'
           AND status = 'active'
           AND last_seen >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)
        """,
        (cutoff,),
    ).fetchall()

    added = 0
    updated = 0

    for fact in facts:
        fact_d = _row_to_dict(fact)
        statement = fact_d.get("statement") or ""
        valid_to = fact_d.get("valid_to")
        if not _is_commitment(statement, valid_to, today):
            continue

        due = _extract_due(statement, valid_to, today)
        waiting = _extract_waiting(statement)
        status = "waiting" if waiting else "open"

        priority = 2
        if due:
            due_d = _parse_iso(due)
            if due_d is not None and (due_d - today_d).days <= 7:
                priority = 1
        if re.search(r"blocker", statement, re.IGNORECASE):
            priority = 1

        title = statement.strip()
        if len(title) > 200:
            title = title[:197].rstrip() + "..."
        topic = fact_d.get("topic") or "ops"
        fact_id = fact_d.get("id")
        loop_id = _loop_id(f"{topic}|{title}|{fact_id or ''}")

        existing = conn.execute(
            "SELECT * FROM open_loops WHERE id = ?", (loop_id,)
        ).fetchone()
        if existing is not None:
            existing_dict = _row_to_dict(existing)
            if existing_dict.get("status") in ("done", "parked"):
                continue
            conn.execute(
                """
                UPDATE open_loops
                   SET status = ?, due_date = ?, waiting_on = ?, priority = ?,
                       updated_at = ?
                 WHERE id = ?
                """,
                (status, due, waiting, priority, now, loop_id),
            )
            updated += 1
        else:
            conn.execute(
                """
                INSERT INTO open_loops
                    (id, fact_id, topic, title, status, due_date, waiting_on,
                     priority, created_at, updated_at, closed_at, source_ref)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'sync')
                """,
                (
                    loop_id,
                    fact_id,
                    topic,
                    title,
                    status,
                    due,
                    waiting,
                    priority,
                    now,
                    now,
                ),
            )
            added += 1

    auto_closed = 0
    auto_parked = 0

    active_loops = conn.execute(
        "SELECT * FROM open_loops WHERE status IN ('open', 'waiting')"
    ).fetchall()

    for loop in active_loops:
        loop_d = _row_to_dict(loop)
        loop_id = loop_d["id"]
        fact_id = loop_d.get("fact_id")

        should_close = False

        fact_subject = None
        fact_seen = None
        if fact_id:
            fact_row = conn.execute(
                "SELECT status, subject, first_seen FROM facts WHERE id = ?", (fact_id,)
            ).fetchone()
            if fact_row is not None:
                fact_subject = fact_row["subject"]
                fact_seen = fact_row["first_seen"]
                if fact_row["status"] in ("superseded", "retired"):
                    should_close = True

        if not should_close and fact_subject:
            since_ts = fact_seen or loop_d.get("created_at") or ""
            newer = conn.execute(
                """
                SELECT statement
                  FROM facts
                 WHERE status = 'active'
                   AND subject = ?
                   AND id <> ?
                   AND first_seen > ?
                """,
                (fact_subject, fact_id or "", since_ts),
            ).fetchall()
            for row in newer:
                if _COMPLETION_RE.search(row["statement"] or ""):
                    should_close = True
                    break

        if should_close:
            conn.execute(
                """
                UPDATE open_loops
                   SET status = 'done', updated_at = ?, closed_at = ?
                 WHERE id = ?
                """,
                (now, now, loop_id),
            )
            auto_closed += 1
            continue

        if loop_d.get("status") == "open":
            created_d = _parse_iso(loop_d.get("created_at"))
            if created_d is not None and (today_d - created_d).days > park_after_days:
                due_d = _parse_iso(loop_d.get("due_date"))
                has_future_due = due_d is not None and due_d >= today_d
                if not has_future_due:
                    conn.execute(
                        """
                        UPDATE open_loops
                           SET status = 'parked', updated_at = ?, closed_at = ?
                         WHERE id = ?
                        """,
                        (now, now, loop_id),
                    )
                    auto_parked += 1

    conn.commit()

    open_total = conn.execute(
        "SELECT COUNT(*) AS c FROM open_loops WHERE status IN ('open', 'waiting')"
    ).fetchone()["c"]

    return {
        "added": added,
        "updated": updated,
        "auto_closed": auto_closed,
        "auto_parked": auto_parked,
        "open_total": open_total,
    }


def top_open(conn, limit: int = 5) -> list[dict]:
    rows = conn.execute(
        """
        SELECT *
          FROM open_loops
         WHERE status IN ('open', 'waiting')
         ORDER BY
               CASE WHEN due_date IS NOT NULL AND due_date <> '' THEN 0 ELSE 1 END,
               due_date ASC,
               priority ASC,
               updated_at DESC
         LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def render_markdown(conn, limit: int = 5) -> list[str]:
    lines: list[str] = []
    for loop in top_open(conn, limit=limit):
        line = f"- [{loop.get('topic') or 'ops'}] {loop.get('title') or ''}"
        due = loop.get("due_date")
        if due:
            line += f" (due {due})"
        waiting = loop.get("waiting_on")
        if waiting:
            line += f" (waiting: {waiting})"
        lines.append(line)
    return lines