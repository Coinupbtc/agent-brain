"""Direct edits from the owner or agents: remember / correct / forget. Owner edits always win."""
from __future__ import annotations

import json

from . import config, db, embed, reconcile
from .index import VecIndex, text_for, text_sha

OWNER_NAMES = {"owner", "you", "user", "me", "coinupbtc"}


def _is_owner(who: str) -> bool:
    return (who or "").lower() in OWNER_NAMES


def remember(statement: str, topic: str, subject: str = "", kind: str = "state", why: str = "",
             pin: bool = False, who: str = "agent", valid_from: str = "") -> str:
    """Store a fact told directly. Reconciled like any other source; the owner's word wins conflicts."""
    statement = " ".join(statement.split())
    if not statement:
        raise ValueError("empty statement")
    if topic not in config.TOPICS:
        raise ValueError(f"unknown topic {topic}")
    from .redact import has_secret
    if has_secret(statement + " " + why):
        raise ValueError("refusing to store something that looks like a secret")
    owner = _is_owner(who)
    now = db.now_utc()
    cand = {"topic": topic, "subject": subject or _subject_guess(statement), "statement": statement,
            "kind": kind, "why": why, "valid_from": valid_from or db.today_local(), "valid_to": "",
            "confidence": 0.99 if owner else 0.85, "quote": statement, "source_ref": f"manual:{who}",
            "role": "user" if owner else "assistant", "ts": now}
    conn = db.open_db()
    ix = VecIndex.load(conn)
    vec = embed.embed([text_for(cand)])
    with reconcile.APPLY_LOCK:
        snap = reconcile.max_rid(conn)
        neigh = [reconcile.neighbors(conn, ix, cand, vec[0])]
    try:
        dec = reconcile.decide([cand], neigh, f"told directly by {who} on {db.today_local()}")
    except Exception:
        # Offline fallback when no local LLM is running at BRAIN_LLM_URL: store directly.
        dec = [{"action": "add", "target": "", "reason": "offline-fallback"}]
    if owner and dec[0]["action"] in ("conflict", "older", "skip"):
        # the owner is the authority on their own memory
        dec[0] = {**dec[0], "action": "update" if dec[0]["target"] else "add", "by": "owner"}
    with reconcile.APPLY_LOCK:
        reconcile.apply(conn, ix, [cand], vec, dec, snap)
        row = conn.execute("SELECT id FROM facts WHERE statement = ? ORDER BY rid DESC LIMIT 1",
                           (statement,)).fetchone()
        fid = row[0] if row else (dec[0]["target"] or "")
        conn.execute("UPDATE facts SET origin=?, pinned=MAX(pinned, ?) WHERE id=?",
                     ("user" if owner else "agent", 1 if (pin or owner) else 0, fid))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (fid, now, "user_edit" if owner else "told",
                      json.dumps({"who": who, "action": dec[0]["action"]})))
        conn.commit()
    return fid


def _subject_guess(statement: str) -> str:
    words = [w.strip(".,;:") for w in statement.split()]
    return " ".join(words[:6])


def correct(fid: str, statement: str, who: str = "owner", why: str = "") -> str:
    """Replace a fact's wording with a correction. The old version stays as history."""
    conn = db.open_db()
    old = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
    if old is None:
        raise ValueError(f"no fact {fid}")
    statement = " ".join(statement.split())
    from .redact import has_secret
    if has_secret(statement):
        raise ValueError("refusing to store something that looks like a secret")
    owner = _is_owner(who)
    now = db.now_utc()
    cand = {"topic": old["topic"], "subject": old["subject"], "statement": statement, "kind": old["kind"],
            "why": why or old["why"], "valid_from": old["valid_from"] or "", "valid_to": old["valid_to"] or "",
            "confidence": 0.99 if owner else 0.9, "quote": statement, "source_ref": f"manual:{who}",
            "role": "user" if owner else "assistant", "ts": now}
    # A correction settles a dispute: copying 'disputed' onto the new version left it disputed with no recorded
    # rival, so nothing could ever clear it (2026-11-06: 10 corrected facts stuck in the owner's Needs You count).
    status = "active" if old["status"] in ("retired", "disputed") else old["status"]
    with reconcile.APPLY_LOCK:
        new_id, rid = reconcile.insert_fact(conn, cand, status,
                                            origin="user" if owner else "agent", pinned=1 if owner else 0)
        conn.execute("UPDATE facts SET first_seen=?, n_sources=? WHERE id=?",
                     (old["first_seen"], old["n_sources"], new_id))
        conn.execute("UPDATE facts SET status='superseded', superseded_by=?, relation='corrected', updated_at=? "
                     "WHERE id=?", (new_id, now, fid))
        # anything that pointed at the old fact now points at the correction
        conn.execute("UPDATE facts SET superseded_by=? WHERE superseded_by=? AND id<>?", (new_id, fid, new_id))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (fid, now, "corrected", json.dumps({"by": new_id, "who": who})))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (new_id, now, "user_edit" if owner else "told", json.dumps({"corrects": fid, "who": who})))
        try:
            v = embed.embed([text_for(cand)])[0]
            conn.execute("INSERT INTO vecs(rid, model, text_sha, vec) VALUES (?,?,?,?)",
                         (rid, embed.MODEL, text_sha(text_for(cand)), embed.to_blob(v)))
        except Exception:  # noqa: BLE001 — ensure_vectors fills it at the next sleep
            pass
        db.bump_generation(conn)
        conn.commit()
    return new_id


def forget(fid: str, reason: str = "", who: str = "owner") -> None:
    """Retire a fact: it never surfaces again unless asked for with --deep. Never deleted."""
    conn = db.open_db()
    f = conn.execute("SELECT status FROM facts WHERE id = ?", (fid,)).fetchone()
    if f is None:
        raise ValueError(f"no fact {fid}")
    with reconcile.APPLY_LOCK:
        conn.execute("UPDATE facts SET status='retired', updated_at=? WHERE id=?", (db.now_utc(), fid))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (fid, db.now_utc(), "retired", json.dumps({"who": who, "reason": reason, "was": f[0]})))
        db.bump_generation(conn)
        conn.commit()


def restore(fid: str, who: str = "owner") -> None:
    conn = db.open_db()
    with reconcile.APPLY_LOCK:
        conn.execute("UPDATE facts SET status='active', updated_at=? WHERE id=? AND status='retired'",
                     (db.now_utc(), fid))
        conn.execute("INSERT INTO events(fact_id, ts, event, detail) VALUES (?,?,?,?)",
                     (fid, db.now_utc(), "restored", json.dumps({"who": who})))
        db.bump_generation(conn)
        conn.commit()
