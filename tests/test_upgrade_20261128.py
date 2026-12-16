"""Unit tests for the 2026-11-28 second-brain upgrade."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TMP = tempfile.mkdtemp(prefix="brain-upgrade-20261128-")
os.environ["BRAIN_DATA"] = TMP
os.environ["BRAIN_DB"] = os.path.join(TMP, "brain.db")
os.environ["BRAIN_STATE"] = os.path.join(TMP, "state")
os.environ["BRAIN_PAGES_DIR"] = os.path.join(TMP, "pages")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainlib import consolidate, db, digest, embed, extract, index, memory, recall, settle, sources  # noqa: E402


def _uvec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(768).astype(np.float32)
    return v / np.linalg.norm(v)


class TestUpgrade20261128(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = db.open_db()

    def setUp(self):
        for tbl in ("facts", "evidence", "events", "vecs", "links", "digests", "episodes", "turns", "cursors", "work"):
            self.conn.execute(f"DELETE FROM {tbl}")
        self.conn.execute("UPDATE meta SET value='1' WHERE key='generation'")
        self.conn.execute("DELETE FROM meta WHERE key='vec_reload_gen'")
        self.conn.commit()

    def _add_fact(self, fid, subject, statement, status="active", kind="state", topic="ops",
                  valid_from="2026-11-01", valid_to=None, seed=1):
        now = db.now_utc()
        cur = self.conn.execute(
            """INSERT INTO facts(id, topic, subject, statement, kind, why, valid_from, valid_to,
                 first_seen, last_seen, recorded_at, updated_at, status, confidence, origin, pinned, n_sources, activation)
               VALUES (?,?,?,?,?,'',?,?,?,?,?,?,?,?, 'extract', 0, 1, -0.5)""",
            (fid, topic, subject, statement, kind, valid_from, valid_to,
             valid_from + "T12:00:00Z", valid_from + "T12:00:00Z", now, now, status, 0.9),
        )
        rid = cur.lastrowid
        v = _uvec(seed)
        self.conn.execute("INSERT INTO vecs(rid, model, text_sha, vec) VALUES (?,?,?,?)",
                          (rid, embed.MODEL, f"sha-{fid}", embed.to_blob(v)))
        self.conn.commit()
        return rid, v

    def test_vecindex_incremental_refresh(self):
        rid1, _ = self._add_fact("f00000001", "alpha", "Alpha fact one.", seed=1)
        ix = index.VecIndex.load(self.conn)
        self.assertEqual(len(ix.rids), 1)
        added, need_full = ix.refresh_delta(self.conn)
        self.assertEqual((added, need_full), (0, False))
        rid2, _ = self._add_fact("f00000002", "beta", "Beta fact two.", seed=2)
        added, need_full = ix.refresh_delta(self.conn)
        self.assertEqual((added, need_full), (1, False))
        self.assertIn(rid2, ix.pos)
        self.assertEqual(ix.mat.shape, (2, 768))

    def test_decay_skips_generation_bump_when_unchanged(self):
        self._add_fact("f00000003", "alpha", "Fresh fact today.", valid_from=db.today_local(), seed=3)
        g0 = db.generation(self.conn)
        res = memory.decay(self.conn)
        self.assertEqual(res["faded"], 0)
        self.assertEqual(res["revived"], 0)
        self.assertEqual(db.generation(self.conn), g0)

    def test_history_regex_catches_when_was_and_were(self):
        self.assertTrue(recall.parse_when("When were the cron fixes 1-4 applied?")[1])
        self.assertTrue(recall.parse_when("When was the fabric re-verified?")[1])
        self.assertTrue(recall.parse_when("What happened to the old watcher?")[1])

    def test_expire_past_valid_to_and_live_digest(self):
        self._add_fact("f00000004", "old", "Temp feature active.", valid_from="2026-07-01", valid_to="2026-08-01", seed=4)
        self._add_fact("f00000005", "cur", "Current feature active.", valid_from="2026-11-01", valid_to=None, seed=5)
        n = settle.expire_past_valid_to(self.conn)
        self.assertEqual(n, 1)
        st = self.conn.execute("SELECT status, relation FROM facts WHERE id='f00000004'").fetchone()
        self.assertEqual((st["status"], st["relation"]), ("superseded", "ended"))
        big = "## Active mode\n" + ("A" * 5000) + "\n## History (old)\n" + ("H" * 5000) + "\n## Raspberry Pi 5\nPi live."
        dig = settle._live_truth_digest(big, max_chars=6000)
        self.assertIn("Active mode", dig)
        self.assertIn("Raspberry Pi 5", dig)
        self.assertNotIn("History (old)", dig)

    def test_merge_case_subjects_and_case_insensitive_digests(self):
        self._add_fact("f00000010", "Spark Console", "Fact A on Spark Console.", seed=10)
        self._add_fact("f00000011", "Spark Console", "Fact B on Spark Console.", seed=11)
        self._add_fact("f00000012", "spark console", "Fact C on spark console.", seed=12)
        out = digest.merge_case_subjects(self.conn)
        self.assertEqual(out["merged_groups"], 1)
        self.assertEqual(out["updated_facts"], 1)
        subjs = {r[0] for r in self.conn.execute("SELECT DISTINCT subject FROM facts")}
        self.assertEqual(subjs, {"Spark Console"})

    def test_recall_surfaces_dream_links(self):
        _, v1 = self._add_fact("f00000020", "gpu monitor", "GPU monitor has 90 local commits ahead.", seed=20)
        self._add_fact("f00000021", "github push", "Last GitHub push carried extra commits.", seed=21)
        self.conn.execute(
            "INSERT INTO links(a, b, relation, insight, so_what, created_at, origin) VALUES (?,?,?,?,?,?,?)",
            ("f00000020", "f00000021", "risk", "Next push may leak local snapshots.", "Inspect before pushing.", db.now_utc(), "dream"),
        )
        self.conn.commit()
        ix = index.VecIndex.load(self.conn)
        with mock.patch.object(embed, "embed_query", return_value=v1), \
             mock.patch.object(embed, "rerank", return_value=[3.0, 1.0]):
            res = recall.query("gpu monitor local commits", k=5, touch=False, conn=self.conn, ix=ix)
        self.assertEqual(len(res.get("links") or []), 1)
        rendered = recall.render(res)
        self.assertIn("⚡ link (risk):", rendered)

    def test_split_chunk_preserves_spans(self):
        t1 = "[2026-11-28 10:00 CST] OWNER: First turn hello world.\n\n"
        t2 = "[2026-11-28 10:01 CST] AI: Second turn reply text.\n\n"
        ch = extract.Chunk(
            t1 + t2, "hdr", "ep:1", "2026-11-28", "episode",
            [(0, len(t1), "2026-11-28T16:00:00Z", "user"), (len(t1), len(t1) + len(t2), "2026-11-28T16:01:00Z", "assistant")],
        )
        a, b = consolidate._split_chunk(ch)
        self.assertEqual(a.text, t1)
        self.assertEqual(b.text, t2)
        self.assertEqual(b.spans[0][0], 0)
        self.assertEqual(b.spans[0][1], len(t2))

    def test_cursor_ts_parser(self):
        ts = sources._parse_cursor_ts("Wednesday, Aug 26, 2026, 2:10 PM (UTC-5)", 0)
        self.assertEqual(ts, "2026-08-26T19:10:00Z")

    def test_why_render_budget_preserves_all_facts(self):
        facts = []
        for i in range(6):
            facts.append({
                "id": f"f0000010{i}",
                "topic": "inference",
                "subject": f"subj {i}",
                "statement": f"Fact {i}: service {i} uses 24G on node1 and must yield before launching cluster {i}.",
                "status": "active",
                "since": "2026-07-12",
                "valid_to": None,
                "n_sources": 2,
                "why": f"Extra distinct cause {i}: UMA memory budget caps at 118G per Spark node.",
                "before": [],
                "evidence": [
                    {"quote": ("Long verbatim source quote " * 8) + f"#{i}a", "role": "note", "source_ref": "a.md", "ts": "2026-07-12T12:00:00Z"},
                    {"quote": ("Second verbose quote " * 8) + f"#{i}b", "role": "note", "source_ref": "b.md", "ts": "2026-07-12T12:00:00Z"},
                ],
            })
        txt = recall.render({"q": "why?", "mode": "why", "at": None, "facts": facts}, width=220, max_chars=1500)
        self.assertLessEqual(len(txt), 1520)
        for i in range(6):
            self.assertIn(f"f0000010{i}", txt)


if __name__ == "__main__":
    unittest.main()
