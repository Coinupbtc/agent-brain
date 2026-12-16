"""Strength and forgetting (ACT-R base-level learning).

Every exposure of a fact (a source mentioning it, or an agent recalling it) adds strength that
fades with age:  A = ln( sum_j (age_j + 0.05 days) ^ -0.5 ).
One mention ~120 days ago with no recall drops below the dormant line; each recall or new mention
lifts it again. Dormant facts stay searchable (deep recall, timelines) but stop surfacing on their own.
Preferences and facts about the owner and people never go dormant. Nothing is ever deleted.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

from . import config, db

HYSTERESIS = 0.3


def activation(ages_days: list[float], d: float = config.DECAY_D) -> float:
    s = sum((max(a, 0.0) + 0.05) ** (-d) for a in ages_days)
    return math.log(s) if s > 0 else -10.0


def decay(conn) -> dict:
    now = time.time()
    exp: dict[str, list[float]] = defaultdict(list)
    for fid, ts in conn.execute("SELECT fact_id, ts FROM evidence WHERE ts IS NOT NULL"):
        exp[fid].append(db.age_days(ts, now))
    for fid, ts in conn.execute("SELECT fact_id, ts FROM events WHERE event IN ('recalled', 'user_edit')"):
        exp[fid].append(db.age_days(ts, now))
    rows = conn.execute("SELECT id, status, kind, topic, pinned, last_seen FROM facts "
                        "WHERE status IN ('active', 'dormant', 'disputed')").fetchall()
    stamp = db.now_utc()
    faded = revived = 0
    for r in rows:
        ages = exp.get(r["id"]) or [db.age_days(r["last_seen"], now)]
        a = activation(ages)
        conn.execute("UPDATE facts SET activation=?, act_at=? WHERE id=?", (round(a, 4), stamp, r["id"]))
        keep = r["pinned"] or r["kind"] in config.NEVER_DORMANT_KINDS or r["topic"] in config.NEVER_DORMANT_TOPICS
        if r["status"] == "active" and not keep and a < config.DORMANT_BELOW:
            conn.execute("UPDATE facts SET status='dormant', updated_at=? WHERE id=?", (stamp, r["id"]))
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (r["id"], stamp, "faded", f'{{"activation": {a:.3f}}}'))
            faded += 1
        elif r["status"] == "dormant" and (keep or a >= config.DORMANT_BELOW + HYSTERESIS):
            conn.execute("UPDATE facts SET status='active', updated_at=? WHERE id=?", (stamp, r["id"]))
            conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                         (r["id"], stamp, "revived", f'{{"activation": {a:.3f}}}'))
            revived += 1
    if faded or revived:
        db.bump_generation(conn)
    conn.commit()
    return {"scored": len(rows), "faded": faded, "revived": revived}


def strength_factor(a: float | None) -> float:
    """Map activation to a ranking multiplier in ~[0.85, 1.15]."""
    if a is None:
        return 1.0
    return 0.85 + 0.3 / (1.0 + math.exp(-(a + 1.0)))
