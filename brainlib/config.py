"""Paths, topics and tunables for the brain. One place, absolute paths."""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path.home()
ROOT = Path(os.environ.get("BRAIN_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA = Path(os.environ.get("BRAIN_DATA", str(ROOT / "data")))
DB_PATH = Path(os.environ.get("BRAIN_DB", str(DATA / "brain.db")))
SNAPSHOTS = DATA / "snapshots"
LOGS = Path(os.environ.get("BRAIN_LOGS", str(HOME / ".local" / "state" / "agent-brain" / "logs")))
STATE = Path(os.environ.get("BRAIN_STATE", str(HOME / ".local" / "state" / "agent-brain")))
SOCKET = Path(os.environ.get("BRAIN_SOCKET", str(STATE / "brain.sock")))
CR_SOCKET = Path(os.environ.get(
    "VAULT_CR_SOCKET", str(HOME / ".local/state/obsidian/contextual-retrieve/cr.sock")))

VAULT = Path(os.environ.get("BRAIN_VAULT", str(HOME / "Documents" / "Obsidian")))
PAGES_DIR = Path(os.environ.get("BRAIN_PAGES_DIR", str(VAULT / "wiki" / "brain")))
ALERT = Path(os.environ.get("BRAIN_ALERT_CMD", "/bin/true"))

LLM_URL = os.environ.get("BRAIN_LLM_URL", "http://127.0.0.1:8888/v1")
LLM_MODEL = os.environ.get("BRAIN_LLM_MODEL", "")      # "" = ask /v1/models
LLM_TIMEOUT = float(os.environ.get("BRAIN_LLM_TIMEOUT", "900"))
# Measured 2026-11-02 on ds41: extraction with thinking ran past 16k tokens on a 6 KB note (6 min, lost);
# without thinking the same note gave 34/34 verbatim-quoted facts. Extraction copies facts out of text,
# so it runs without thinking; the judgment steps (reconcile, dream) think (owner rule: quality first).
EXTRACT_EFFORT = os.environ.get("BRAIN_EXTRACT_EFFORT", "none")
JUDGE_EFFORT = os.environ.get("BRAIN_JUDGE_EFFORT", "high")             # reconcile decisions (the core judgment)
# Per-step thinking budgets (2026-11-19): "none", a name, or 1-100 (dsgb10 reads the number; see llm.thinking_fields).
# Measured before choosing — see the "2026-11-19 optimization" section of wiki/system/brain-system.md.
# A/B on real prompts 2026-11-19 (same prompt at both budgets): settle verdicts 75 vs 30 agreed on 84 of 86 facts (the one
# "no" that differed was wrong at 75), 0 vs 2/12 runaways, -36 % time; digests 75 vs 20: 0 vs 2/6 runaways (their no-thinking
# fallbacks overran the length), -48 % time, same facts; reconcile 75 vs 40 agreed 41/45 but every difference at 40 dropped a
# detail ("same" instead of refine/add) -> the core judgment stays "high".
SETTLE_EFFORT = os.environ.get("BRAIN_SETTLE_EFFORT", "30")             # cascade / late-arrival verdicts
REALITY_EFFORT = os.environ.get("BRAIN_REALITY_EFFORT", "high")         # stack facts vs CURRENT.md (not measured: unchanged)
DIGEST_EFFORT = os.environ.get("BRAIN_DIGEST_EFFORT", "none")           # one-paragraph gists (2026-12-14 A/B: 2.8s vs 61-142s + 8k runaways; digest.py trims cleanly <= DIGEST_CHARS)
DREAM_EFFORT = os.environ.get("BRAIN_DREAM_EFFORT", "high")
COURT_EFFORT = os.environ.get("BRAIN_COURT_EFFORT", "high")             # disputes
SETTLE_WORKERS = int(os.environ.get("BRAIN_SETTLE_WORKERS", "3"))
WORKERS = int(os.environ.get("BRAIN_WORKERS", "2"))
# Batch work never makes anyone wait: before each item, pause while the engine has a queue.
POLITE = os.environ.get("BRAIN_POLITE", "1") not in ("0", "false", "no")
POLITE_OTHERS = int(os.environ.get("BRAIN_POLITE_OTHERS", "1"))   # dsgb10: hold while >= N other requests are in flight
SLEEP_POLITE_OTHERS = int(os.environ.get("BRAIN_SLEEP_POLITE_OTHERS", "3"))  # … in the nightly sleep
# Delta learning (2026-11-19): a note learned before is re-read only where it changed (brainlib/delta.py). Off: 0.
DELTA = os.environ.get("BRAIN_DELTA", "1") not in ("0", "false", "no")

TZ = os.environ.get("BRAIN_TZ", "UTC")

# Never read these, whatever a source adapter finds.
NEVER_READ = [HOME / ".ssh", HOME / ".aws", HOME / ".gnupg", HOME / ".config" / "gh", HOME / ".netrc"]

TOPICS: dict[str, str] = {
    "you": "the owner as a person: identity, background, preferences, values, habits, how they like to work and be spoken to",
    "people": "other people and organizations in the owner's life: family, friends, contacts, collaborators, companies",
    "career": "jobs, job search, resume, employer, interviews, conferences, professional reputation",
    "sites": "the owner's public websites, GitHub account, public repos, portfolio and publishing",
    "inference": "local AI models, serving engines, endpoints, benchmarks, model switches and recipes",
    "hermes": "the Hermes agent stack: profiles (orch, builder, ...), gateways, Telegram bots, hooks, skills, agent crons",
    "hardware": "the DGX Sparks, GB10, CX7 networking, clocks, firmware, disks, RAM, power and UPS",
    "home-network": "Raspberry Pi, Start9, router, tailnet, firewall, home devices and the services on them",
    "ops": "monitoring, alerts, schedulers, backups, out-of-memory incidents and stack maintenance",
    "memory": "the second brain itself: Obsidian vault, recall, memory files, this brain",
    "projects": "active software and hardware projects, releases, roadmaps",
    "security": "security hardening, access controls, audits, secrets hygiene",
    "crypto": "crypto markets, coins, exchanges, Bitcoin and trading research in general",
    "workflow": "repeatable workflows, automation, CI/CD, and checklists",
    "games": "games and the arcade: builds, engines, assets, QA lane",
    "media": "music, video and image generation (Music3, H3, Comfy) and creative projects",
    "miners": "Bitcoin miners (Bitaxe, NerdQaxe), their firmware and tuning",
    "betting": "sports betting and BetIntel",
    "research": "research findings, ideas, theses, reading and AI news",
    "money": "income lanes, spending, purchases and budget outside trading",
    "other": "anything that fits no other topic",
}
TOPIC_TITLES = {
    "you": "You", "people": "People", "career": "Career", "sites": "Sites & GitHub", "inference": "Inference",
    "hermes": "Hermes agents", "hardware": "Hardware", "home-network": "Home network", "ops": "Ops",
    "memory": "Memory system", "projects": "Projects", "security": "Security & hardening",
    "crypto": "Crypto", "workflow": "Workflows", "games": "Games & arcade", "media": "Media & creative",
    "miners": "Miners", "betting": "Betting", "research": "Research", "money": "Money", "other": "Other",
}
KINDS = ["state", "event", "decision", "preference", "lesson", "plan"]

# Strength / forgetting (ACT-R base-level learning): A = ln(sum (age_days + eps)^-d)
DECAY_D = 0.5
DORMANT_BELOW = float(os.environ.get("BRAIN_DORMANT_BELOW", "-2.4"))  # ~1 exposure 120 days ago
NEVER_DORMANT_KINDS = {"preference", "lesson"}  # lessons = procedural memory: keep them surfacing
NEVER_DORMANT_TOPICS = {"you", "people"}

# Gist layer: subjects with at least this many current facts get a nightly one-paragraph digest
DIGEST_MIN_FACTS = int(os.environ.get("BRAIN_DIGEST_MIN_FACTS", "6"))
DIGEST_MAX = int(os.environ.get("BRAIN_DIGEST_MAX", "40"))          # subjects (re)written per night
DIGEST_CHARS = int(os.environ.get("BRAIN_DIGEST_CHARS", "480"))
# Daytime naps: hourly, only while the engine is idle (connections <= NAP_MAX_CONNECTIONS, nobody waiting)
NAP_ITEMS = int(os.environ.get("BRAIN_NAP_ITEMS", "8"))
NAP_WORKERS = int(os.environ.get("BRAIN_NAP_WORKERS", "2"))
NAP_MINUTES = float(os.environ.get("BRAIN_NAP_MINUTES", "40"))
NAP_MAX_CONNECTIONS = int(os.environ.get("BRAIN_NAP_MAX_CONNECTIONS", "2"))
NAP_REALITY = int(os.environ.get("BRAIN_NAP_REALITY", "15"))            # stack facts vs CURRENT.md per nap (one judge call)
NAP_REALITY_TIER0 = int(os.environ.get("BRAIN_NAP_REALITY_TIER0", "45"))  # … when CURRENT.md itself was just learned
NAP_COURT_PAIRS = int(os.environ.get("BRAIN_NAP_COURT_PAIRS", "25"))     # disputes ruled per nap (3 per model call)
NAP_SETTLE_LATE_CALLS = int(os.environ.get("BRAIN_NAP_SETTLE_LATE_CALLS", "20"))  # late-arrival groups per nap
COURT_MAX = int(os.environ.get("BRAIN_COURT_MAX", "150"))                # disputes ruled per night

# Retrieval
STATUS_WEIGHT = {"active": 1.0, "disputed": 0.9, "dormant": 0.6, "superseded": 0.4, "retired": 0.0}
HOOK_MAX_CHARS = int(os.environ.get("BRAIN_HOOK_MAX", "1500"))
REALITY_MAX = int(os.environ.get("BRAIN_REALITY_MAX", "150"))   # old stack facts checked against CURRENT per night
