# Agent Brain

**Local-first shared memory for multi-agent coding setups — dated facts, decisions, and conversation episodes in one SQLite file.**

![Agent Brain](docs/hero.png)

---

## At a glance

| | |
|---|---|
| **What it is** | A SQLite FTS5 + dated-fact memory CLI shared across Claude Code, Codex, Cursor, Antigravity, Hermes, and Grok. |
| **What it is for** | Stops CLI agents from forgetting decisions, configs, or repeating solved bugs across sessions. |
| **How to use** | `./setup.sh` then `./demo.sh` |
| **Requirements** | Python 3.10+, zero external pip dependencies for the core CLI |
| **License** | MIT |

---

## 60-Second Quickstart

```bash
git clone https://github.com/Coinupbtc/agent-brain.git
cd agent-brain

# Isolated 3-second walkthrough — uses a throwaway database, touches nothing else
./demo.sh

# Install: symlinks ~/.local/bin/brain and initializes data/brain.db
./setup.sh
```

That's it. `brain` is now on your `PATH` and every agent on your machine can read and write the same memory.

---

## Core CLI Commands

```bash
# Store a dated fact with its rationale
brain remember "Postgres connection pool capped at 20 for the ingest worker" \
  --topic ops --why "Higher values exhausted file descriptors under burst load"

# Ask a question in natural language (FTS5-backed)
brain recall "why is the ingest pool capped"

# What do we know about a topic, in date order?
brain when "ops"

# Why was a decision made?
brain why "ingest pool"

# Conversation episodes touching a topic
brain episodes "ops"

# Inspect a single fact by id
brain show 42

# Health check: counts, database path, last write
brain stats
```

### The supersede arrow `⟲`

Dated facts never silently vanish. When a newer fact replaces an older one on the same topic, the old row is marked superseded and the new row points back at it:

```
⟲ 2026-11-02  ops  Postgres connection pool capped at 20 for the ingest worker
  2026-12-14  ops  Postgres connection pool raised to 40 after fd limit fix
```

`brain when "ops"` shows the current fact with the `⟲` marker and the full chain beneath it, so you can always answer *"what did we believe before, and when did it change?"* — no history is lost, and no agent is misled by a stale value.

---

## Multi-Agent Hook Integration

### Claude Code

```bash
./setup.sh --claude-hook
```

This registers a `UserPromptSubmit` hook so Claude Code automatically recalls relevant dated facts before each prompt — no manual `brain recall` needed.

### Optional: local LLM extraction

Point `BRAIN_LLM_URL` at any local OpenAI-compatible endpoint to enable automatic fact extraction and nightly `sleep` / `consolidate` / `dream` cycles that merge duplicates, resolve supersedes, and summarize episodes:

```bash
export BRAIN_LLM_URL="http://localhost:11434/v1"
```

Without it, everything still works — facts are stored verbatim and searchable.

### Optional: Obsidian export

```bash
export BRAIN_VAULT="$HOME/notes/brain"
```

Writes human-readable markdown pages per topic into your vault, kept in sync on each write.

---

## Privacy & Safety by Design

- **`NEVER_READ` defaults** block `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config/gh`, and `~/.netrc` from ever being ingested.
- **Automatic redaction** in `brainlib/redact.py` scrubs tokens, keys, and credentials before anything is stored.
- **100% local** — a single SQLite file at `data/brain.db`. Zero cloud vector DB, zero telemetry, zero network calls unless you explicitly configure `BRAIN_LLM_URL`.

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BRAIN_DATA` | `./data` | Base directory for the database and state files |
| `BRAIN_DB` | `$BRAIN_DATA/brain.db` | Path to the SQLite database |
| `BRAIN_STATE` | `$BRAIN_DATA/state.json` | Path to the CLI state file |
| `BRAIN_LLM_URL` | *(unset)* | Local OpenAI-compatible endpoint for extraction and consolidation |
| `BRAIN_VAULT` | *(unset)* | Obsidian vault directory for markdown page export |
| `BRAIN_TZ` | system local | Timezone used for dated facts |
| `BRAIN_ALERT_CMD` | *(unset)* | Shell command invoked on memory alerts |

---

## Testing

```bash
python3 -m unittest tests/test_oss_smoke.py
```

---

MIT licensed. Contributions welcome — open an issue or a PR.