"""Unit tests for the 2026-12-14 second-brain upgrade."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="brain-upgrade-20261214-")
os.environ["BRAIN_DATA"] = TMP
os.environ["BRAIN_DB"] = os.path.join(TMP, "brain.db")
os.environ["BRAIN_STATE"] = os.path.join(TMP, "state")
os.environ["BRAIN_PAGES_DIR"] = os.path.join(TMP, "pages")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainlib import config, court, db, dream, entities, feeds, loops, pages, recall, telemetry  # noqa: E402


class TestUpgrade20261214(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = db.open_db()

    def setUp(self):
        for tbl in ("facts", "evidence", "events", "vecs", "links", "digests", "episodes", "turns",
                    "cursors", "work", "entities", "entity_aliases", "open_loops", "recall_log"):
            self.conn.execute(f"DELETE FROM {tbl}")
        self.conn.execute("UPDATE meta SET value='1' WHERE key='generation'")
        self.conn.commit()

    def _add_fact(self, fid, subject, statement, status="active", kind="state", topic="ops",
                  valid_from="2026-11-01", valid_to=None, confidence=0.9, pinned=0, n_sources=1,
                  first_seen=None, last_seen=None, updated_at=None):
        now = db.now_utc()
        first_seen = first_seen or (valid_from + "T12:00:00Z")
        last_seen = last_seen or first_seen
        updated_at = updated_at or now
        self.conn.execute(
            """INSERT INTO facts(id, topic, subject, statement, kind, why, valid_from, valid_to,
                 first_seen, last_seen, recorded_at, updated_at, status, confidence, origin, pinned, n_sources, activation)
               VALUES (?,?,?,?,?,'',?,?,?,?,?,?,?,?, 'extract', ?, ?, -0.5)""",
            (fid, topic, subject, statement, kind, valid_from, valid_to,
             first_seen, last_seen, now, updated_at, status, confidence, pinned, n_sources),
        )
        self.conn.commit()

    def test_b1_history_render_keeps_top_score(self):
        items = []
        for i in range(5):
            items.append({
                "id": f"f0000000{i}",
                "topic": "ops",
                "subject": f"subject {i}",
                "statement": f"Old history fact number {i} with some detail text.",
                "kind": "state",
                "status": "superseded",
                "since": "2026-01-01",
                "valid_to": "2026-02-01",
                "score": 0.50,
                "n_sources": 1,
                "why": "",
                "before": [],
                "evidence": [],
            })
        items.append({
            "id": "fdeadbeef",
            "topic": "ops",
            "subject": "newest subject",
            "statement": "Newest history fact with the highest score.",
            "kind": "state",
            "status": "superseded",
            "since": "2026-11-01",
            "valid_to": "2026-11-15",
            "score": 0.95,
            "n_sources": 1,
            "why": "",
            "before": [],
            "evidence": [],
        })
        res = {"q": "history?", "mode": "history", "at": None, "facts": items}
        rendered = recall.render(res, max_chars=520, width=180)
        self.assertIn("fdeadbeef", rendered)

    def test_b2_entities_version_guard(self):
        self._add_fact("f00000001", "Bambu Lab H2C", "Bambu Lab H2C fact one.", topic="hardware")
        self._add_fact("f00000002", "Bambu Lab H2C", "Bambu Lab H2C fact two.", topic="hardware")
        self._add_fact("f00000003", "Bambu Lab H2C printer", "Bambu Lab H2C printer fact.", topic="hardware")
        self._add_fact("f00000004", "SparkFly v2 drone", "SparkFly v2 drone fact.", topic="hardware")
        self._add_fact("f00000005", "SparkFly v3 drone", "SparkFly v3 drone fact.", topic="hardware")
        self._add_fact("f00000006", "owner's system", "owner's system fact.", topic="hardware")
        self._add_fact("f00000007", "owner's laptop", "owner's laptop fact.", topic="hardware")

        entities.consolidate_subjects(self.conn)

        subjs = {r[0] for r in self.conn.execute("SELECT DISTINCT subject FROM facts WHERE topic='hardware'")}
        self.assertIn("Bambu Lab H2C", subjs)
        self.assertNotIn("Bambu Lab H2C printer", subjs)
        alias = self.conn.execute(
            "SELECT 1 FROM entity_aliases WHERE alias_norm = ?", ("bambu lab h2c printer",)
        ).fetchone()
        self.assertIsNotNone(alias)
        self.assertIn("SparkFly v2 drone", subjs)
        self.assertIn("SparkFly v3 drone", subjs)
        self.assertIn("owner's system", subjs)
        self.assertIn("owner's laptop", subjs)

    def test_b3_loops_filter_and_autoclose(self):
        today = db.today_local()
        self.assertFalse(loops._is_commitment("Are you making these fresh?", None, today))
        self.assertFalse(loops._is_commitment("Maybe one day build a rocket", None, today))
        self.assertFalse(loops._is_commitment("On 2026-11-18 the owner fixed X", None, today))
        self.assertTrue(loops._is_commitment("Blocker: wire Ko-fi payment rail for song-shop.", None, today))

        self._add_fact(
            "f00000010", "song-shop", "Blocker: wire Ko-fi payment rail for song-shop.",
            kind="plan", topic="ops", valid_from=today,
            first_seen=db.now_utc(), last_seen=db.now_utc(),
        )
        res = loops.sync_from_facts(self.conn)
        self.assertGreaterEqual(res["open_total"], 1)

        self.conn.execute("UPDATE facts SET status='superseded' WHERE id='f00000010'")
        self.conn.commit()
        res2 = loops.sync_from_facts(self.conn)
        self.assertGreaterEqual(res2["auto_closed"], 1)
        self.assertEqual(res2["open_total"], 0)

    def test_b4_dream_verify_and_status(self):
        self._add_fact(
            "f00000020", "drone handoff",
            "The Wilson Ernst drone handoff and reference folder are stored",
            topic="hardware",
        )
        self._add_fact(
            "f00000021", "speed-quad",
            "The speed-quad project records that no files have been released",
            topic="hardware",
        )
        a = dict(self.conn.execute("SELECT * FROM facts WHERE id='f00000020'").fetchone())
        b = dict(self.conn.execute("SELECT * FROM facts WHERE id='f00000021'").fetchone())
        ok, note = dream._verify_dream(self.conn, a, b, "The research assets are sitting unused", "Check folder")
        self.assertFalse(ok)

        self._add_fact("f00000022", "alpha", "Alpha service runs on node1.", topic="ops")
        self._add_fact("f00000023", "beta", "Beta service runs on node2.", topic="ops")
        c = dict(self.conn.execute("SELECT * FROM facts WHERE id='f00000022'").fetchone())
        d = dict(self.conn.execute("SELECT * FROM facts WHERE id='f00000023'").fetchone())
        ok2, note2 = dream._verify_dream(self.conn, c, d, "Both services share a deployment window.", "Check logs")
        self.assertTrue(ok2)
        self.assertEqual(note2, "verified")

        now = db.now_utc()
        cur = self.conn.execute(
            "INSERT INTO links(a, b, relation, insight, so_what, created_at, origin, status, verified_note, updated_at) "
            "VALUES (?,?,?,?,?,?,'dream','open','',?)",
            ("f00000020", "f00000021", "risk", "insight text", "so what text", now, now),
        )
        link_id = cur.lastrowid
        self.conn.commit()
        self.assertTrue(dream.set_status(self.conn, link_id, "dismissed", "verified false positive"))
        row = self.conn.execute("SELECT status FROM links WHERE id = ?", (link_id,)).fetchone()
        self.assertEqual(row["status"], "dismissed")

    def test_b4_dispute_archive_non_owner(self):
        old_ts = "2026-10-01T12:00:00Z"
        self._add_fact(
            "f00000030", "betting", "Betting fact disputed.", status="disputed", topic="betting",
            valid_from="2026-10-01", first_seen=old_ts, last_seen=old_ts, updated_at=old_ts,
        )
        self._add_fact(
            "f00000031", "money", "Money fact disputed.", status="disputed", topic="money",
            valid_from="2026-10-01", first_seen=old_ts, last_seen=old_ts, updated_at=old_ts,
        )
        court.archive_stale_non_owner(self.conn, older_than_days=30)
        betting = self.conn.execute("SELECT status FROM facts WHERE id='f00000030'").fetchone()["status"]
        money = self.conn.execute("SELECT status FROM facts WHERE id='f00000031'").fetchone()["status"]
        self.assertEqual(betting, "dormant")
        self.assertEqual(money, "disputed")

    def test_b5_telemetry_and_pins(self):
        telemetry.log_recall(self.conn, agent="test", q="what is the gpu budget?", mode="query",
                             n_hits=3, top_score=0.85, ms=12)
        telemetry.log_recall(self.conn, agent="test", q="unknown thing", mode="query",
                             n_hits=0, top_score=0.22, ms=8)
        report = telemetry.gap_report(self.conn, days=7, write_page=True)
        self.assertEqual(report["total_calls"], 2)
        self.assertEqual(report["zero_hit_calls"], 1)
        self.assertTrue((config.PAGES_DIR / "brain-gaps.md").is_file())

        self._add_fact(
            "f00000040", "owner rule", "Owner rule: always update Obsidian after changes.",
            kind="preference", topic="ops", confidence=0.95, n_sources=3,
        )
        self._add_fact(
            "f00000041", "crash", "On 2026-12-01 X crashed",
            kind="state", topic="ops", confidence=0.95, n_sources=3,
        )
        telemetry.curate_pins(self.conn, target_max=5)
        rule_pin = self.conn.execute("SELECT pinned FROM facts WHERE id='f00000040'").fetchone()["pinned"]
        crash_pin = self.conn.execute("SELECT pinned FROM facts WHERE id='f00000041'").fetchone()["pinned"]
        self.assertEqual(rule_pin, 1)
        self.assertEqual(crash_pin, 0)
        gaps_text = (config.PAGES_DIR / "brain-gaps.md").read_text(encoding="utf-8")
        self.assertTrue(gaps_text.startswith("---\n"))
        self.assertIn("[[brain-index|Brain]]", gaps_text)
        self.assertNotIn("{'calls':", gaps_text)

    def test_b3_loops_subject_autoclose_and_manual_reopen(self):
        old_ts = "2026-12-10T10:00:00Z"
        new_ts = "2026-12-14T10:00:00Z"
        self._add_fact(
            "f00000050", "song-shop payment", "Blocker: wire Ko-fi payment rail for song-shop.",
            kind="plan", topic="sites", first_seen=old_ts, last_seen=old_ts, updated_at=old_ts,
        )
        self._add_fact(
            "f00000051", "unrelated-other", "Blocker: ship mobile banner update.",
            kind="plan", topic="sites", first_seen=old_ts, last_seen=old_ts, updated_at=old_ts,
        )
        r1 = loops.sync_from_facts(self.conn)
        self.assertEqual(r1["open_total"], 2)
        # An unrelated completion fact whose subject equals topic 'sites' must NOT close either loop
        self._add_fact(
            "f00000052", "sites", "The old sites layout was completed and shipped.",
            kind="event", topic="sites", first_seen=new_ts, last_seen=new_ts, updated_at=new_ts,
        )
        r2 = loops.sync_from_facts(self.conn)
        self.assertEqual(r2["auto_closed"], 0)
        # A completion fact on the exact subject 'song-shop payment' closes ONLY that loop
        self._add_fact(
            "f00000053", "song-shop payment", "The song-shop payment rail is now live and shipped.",
            kind="event", topic="sites", first_seen=new_ts, last_seen=new_ts, updated_at=new_ts,
        )
        r3 = loops.sync_from_facts(self.conn)
        self.assertEqual(r3["auto_closed"], 1)
        self.assertEqual(r3["open_total"], 1)
        # Manual re-add reopens a closed loop
        lp = loops.add(self.conn, title="manual task", topic="ops", source_ref="manual")
        loops.set_status(self.conn, lp["id"], "done")
        reopened = loops.add(self.conn, title="manual task", topic="ops", source_ref="manual")
        self.assertEqual(reopened["status"], "open")
        self.assertIsNone(reopened["closed_at"])

    def test_b2_entities_multitopic_preserved(self):
        # Same subject across two topics must not clobber active counts
        self._add_fact("f00000060", "Spark Console", "Active in sites.", topic="sites", status="active")
        self._add_fact("f00000061", "Spark Console", "Active in sites 2.", topic="sites", status="active")
        self._add_fact("f00000062", "Spark Console app", "Alias in sites.", topic="sites", status="active")
        self._add_fact("f00000063", "Spark Console", "Superseded in ops.", topic="ops", status="superseded")
        res = entities.consolidate_subjects(self.conn)
        self.assertGreaterEqual(res["merged_subjects"], 1)
        subj = self.conn.execute("SELECT subject FROM facts WHERE id='f00000062'").fetchone()["subject"]
        self.assertEqual(subj, "Spark Console")

    def test_b4_pages_index_skips_dismissed_dreams(self):
        now = db.now_utc()
        self._add_fact("f00000070", "s1", "Fact A.", topic="ops")
        self._add_fact("f00000071", "s2", "Fact B.", topic="hardware")
        self.conn.execute(
            "INSERT INTO links(a, b, relation, insight, so_what, created_at, origin, status) "
            "VALUES ('f00000070','f00000071','risk','DISMISSED_DREAM_SENTINEL','fix',?,'dream','dismissed')", (now,)
        )
        self.conn.commit()
        idx_md = pages.render_index(self.conn, {})
        self.assertNotIn("DISMISSED_DREAM_SENTINEL", idx_md)
        self.assertIn("[[brain-gaps|Gaps]]", idx_md)

    def test_b5_feeds_h2c_schema_and_frontmatter(self):
        # Float Unix epoch ts (as written by h2c-watch.py) must render as YYYY-MM-DD HH:MM, never a raw float
        rendered = feeds._h2c_render([{
            "ts": 1797297770.42, "state": "FINISH", "mc_percent": 100,
            "duration_min": 42.5, "plate": "Textured PEI | Plate", "filaments": ["PLA"],
            "hms_count": 0, "visual_checks": 2, "alerted_kinds": [],
        }])
        self.assertTrue(rendered.startswith("---\n"))
        self.assertIn("| Date | State | % | Duration (min) | Plate | Filaments | HMS | Visual Checks | Alerts |", rendered)
        self.assertNotIn("1797297770", rendered)
        self.assertIn("Textured PEI \\| Plate", rendered)
        self.assertIn("| 42.5 |", rendered)
        self.assertIn("PLA", rendered)
        body = feeds._strip_frontmatter("---\ncreated: 2026-12-15\n---\n# Trip 2026-12-19\n")
        self.assertNotIn("2026-12-15", body)
        self.assertIn("2026-12-19", body)

    def test_b2_entities_same_alias_two_active_topics_and_reconcile_alias(self):
        import numpy as np
        from brainlib import index, reconcile
        # Same alias string 'widget app' in TWO different active topics -> each merges into its own topic canonical
        self._add_fact("f00000080", "Widget", "Canon in sites 1.", topic="sites")
        self._add_fact("f00000081", "Widget", "Canon in sites 2.", topic="sites")
        self._add_fact("f00000082", "widget app", "Alias in sites.", topic="sites")
        self._add_fact("f00000083", "Widget Tool", "Canon in ops 1.", topic="ops")
        self._add_fact("f00000084", "Widget Tool", "Canon in ops 2.", topic="ops")
        self._add_fact("f00000085", "widget app", "Alias in ops.", topic="ops")
        res = entities.consolidate_subjects(self.conn)
        self.assertEqual(res["merged_subjects"], 2)
        s_sites = self.conn.execute("SELECT subject FROM facts WHERE id='f00000082'").fetchone()["subject"]
        s_ops = self.conn.execute("SELECT subject FROM facts WHERE id='f00000085'").fetchone()["subject"]
        self.assertEqual(s_sites, "Widget")
        self.assertEqual(s_ops, "Widget Tool")
        # Verify reconcile._canonical_subject calls topic-scoped entities.resolve_alias for BOTH topics
        ix = index.VecIndex()
        resolved_sites = reconcile._canonical_subject(
            self.conn, ix, {"subject": "widget app", "topic": "sites"}, np.zeros(768, dtype=np.float32), None, "add"
        )
        resolved_ops = reconcile._canonical_subject(
            self.conn, ix, {"subject": "widget app", "topic": "ops"}, np.zeros(768, dtype=np.float32), None, "add"
        )
        self.assertEqual(resolved_sites, "Widget")
        self.assertEqual(resolved_ops, "Widget Tool")

    def test_c1_h2c_watch_offline_dry_run_and_discover_rate_limit(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("h2c_watch", "/home/example/scripts/h2c/h2c-watch.py")
        hw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hw)
        import shutil
        tdir = Path(tempfile.mkdtemp(prefix="h2c-test-"))
        self.addCleanup(lambda: shutil.rmtree(tdir, ignore_errors=True))
        hw.STATE_DIR = tdir
        hw.STATE_FILE = tdir / "state.json"
        hw.PRINT_LOG = tdir / "print-log.jsonl"
        calls = []
        def fake_run(cmd, timeout, extra_env=None):
            calls.append((cmd, extra_env or {}))
            return None  # offline
        with mock.patch.object(hw, "_run", side_effect=fake_run):
            # 1) Offline --dry-run must pass H2C_NO_AUTO_DISCOVER=1, NOT call discover, and NOT write state.json
            r_dry = hw.check_once(dry_run=True)
            self.assertEqual(r_dry["state"], "offline")
            self.assertFalse(hw.STATE_FILE.exists())
            self.assertFalse(any("discover" in c for c, _ in calls))
            self.assertTrue(all(env.get("H2C_NO_AUTO_DISCOVER") == "1" for _, env in calls))
            # 2) Real offline tick 1 calls discover once and persists last_discover_ts
            calls.clear()
            hw.check_once(dry_run=False)
            self.assertEqual(sum(1 for c, _ in calls if "discover" in c), 1)
            st1 = hw._load_state()
            self.assertGreater(float(st1.get("last_discover_ts") or 0), 0)
            # 3) Real offline tick 2 within 30 min must NOT call discover again!
            calls.clear()
            hw.check_once(dry_run=False)
            self.assertEqual(sum(1 for c, _ in calls if "discover" in c), 0)
        # 4) Verify real h2c.py load_credentials() honors H2C_NO_AUTO_DISCOVER=1 (never calls maybe_rediscover)
        spec_h2c = importlib.util.spec_from_file_location("h2c_cli", "/home/example/scripts/h2c/h2c.py")
        h2c_mod = importlib.util.module_from_spec(spec_h2c)
        sys.modules[spec_h2c.name] = h2c_mod
        spec_h2c.loader.exec_module(h2c_mod)
        with mock.patch.dict(os.environ, {"H2C_NO_AUTO_DISCOVER": "1"}):
            with mock.patch.object(h2c_mod, "maybe_rediscover") as m_redisc:
                h2c_mod.load_credentials()
                m_redisc.assert_not_called()

    def test_c2_reaper_cadence_math(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("reaper", "/home/example/.hermes/scripts/automation-reaper.py")
        rp = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = rp
        spec.loader.exec_module(rp)
        # OS cron hourly & multi-minute hourly
        self.assertAlmostEqual(rp._schedule_runs_per_week({"expr": "40 * * * *"}), 168.0)
        self.assertAlmostEqual(rp._schedule_runs_per_week({"expr": "8,23,38,53 * * * *"}), 672.0)
        self.assertAlmostEqual(rp._schedule_runs_per_week({"expr": "*/5 * * * *"}), 2016.0)
        # Systemd timers: *:0/2, 5m short suffix, 07..23:25:00 range
        for txt, expected in (
            ("[Timer]\nOnCalendar=*:0/2\n", 5040.0),
            ("[Timer]\nOnUnitActiveSec=5m\n", 2016.0),
            ("[Timer]\nOnCalendar=*-*-* 07..23:25:00\n", 119.0),
        ):
            mres = mock.MagicMock(returncode=0, stdout=txt)
            with mock.patch.object(rp.subprocess, "run", return_value=mres):
                self.assertAlmostEqual(rp._systemd_rpw("test.timer"), expected)


if __name__ == "__main__":
    unittest.main()