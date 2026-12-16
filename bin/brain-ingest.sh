#!/bin/bash
# brain hourly ingest — copies new conversation turns into the episode store (no LLM, ~15 s, <100 MB).
# Same-day "exact words" recall across agents. Pages Discord #page only after 3 failures in a row.
set -uo pipefail
BRAIN=${BRAIN_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/brain
ALERT="${ALERT_CMD:-${BRAIN_ALERT_CMD:-true}}"  # overridable for failure-path tests
LOG=$HOME/logs/brain/ingest.log
FAILS=$HOME/.local/state/brain/ingest-fails
mkdir -p $HOME/logs/brain $HOME/.local/state/brain
if [[ -f "$LOG" ]] && [[ $(wc -c <"$LOG") -gt 1000000 ]]; then tail -c 200000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
OUT=$(/usr/bin/python3 "$BRAIN" ingest 2>&1); RC=$?
echo "$(date -Is) rc=$RC $OUT" >> "$LOG"
if [[ $RC -eq 0 ]]; then echo 0 > "$FAILS"; exit 0; fi
N=$(( $(cat "$FAILS" 2>/dev/null || echo 0) + 1 )); echo "$N" > "$FAILS"
if [[ $N -eq 3 ]]; then
  "$ALERT" --channel page --plain "❌ brain ingest failed 3 hours in a row $(date -Is): $(echo "$OUT" | tail -2) · log $LOG" >/dev/null 2>&1 || true
fi
exit "$RC"
