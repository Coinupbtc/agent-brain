"""Self-contained smoke tests for agent-brain (isolated temp DB, zero network required)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = str(ROOT / "brain")


class AgentBrainSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = os.environ.copy()
        self.env["BRAIN_ROOT"] = str(ROOT)
        self.env["BRAIN_DATA"] = self.tmp.name
        self.env["BRAIN_DB"] = os.path.join(self.tmp.name, "brain.db")
        self.env["BRAIN_STATE"] = os.path.join(self.tmp.name, "state")
        self.env["BRAIN_SOCKET"] = os.path.join(self.tmp.name, "brain.sock")
        self.env["BRAIN_LLM_URL"] = "http://127.0.0.1:1/offline"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, CLI, *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_remember_recall_why_and_status(self) -> None:
        r1 = self.run_cli("remember", "API gateway listens on port 8080", "--topic", "ops", "--why", "Standard reverse proxy target")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        r2 = self.run_cli("recall", "API gateway port")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("8080", r2.stdout)
        r3 = self.run_cli("why", "API gateway")
        self.assertEqual(r3.returncode, 0, r3.stderr)
        self.assertIn("reverse proxy", r3.stdout)
        r4 = self.run_cli("stats")
        self.assertEqual(r4.returncode, 0, r4.stderr)

    def test_redact_masks_secrets(self) -> None:
        sys.path.insert(0, str(ROOT))
        from brainlib import redact
        cleaned = redact.redact("token=" + "ghp_" + "1234567890abcdef" * 2 + "1234")
        self.assertNotIn("1234567890abcdef", cleaned)


if __name__ == "__main__":
    unittest.main()
