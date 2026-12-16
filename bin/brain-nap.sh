#!/bin/bash
# brain daytime nap — fresh conversations and tier-1 notes become facts while the engine is idle (hourly timer
# brain-nap.timer, 07:25–23:25). Skips quietly when the chat model is in use, down, or the sleep is running.
# Pages Discord #page only after 3 real failures in a row. Log: ~/logs/brain/nap.log · state: ~/.local/state/brain/last-nap.json
set -uo pipefail
BRAIN=${BRAIN_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/brain
ALERT="${ALERT_CMD:-${BRAIN_ALERT_CMD:-true}}"
LOG=$HOME/logs/brain/nap.log
FAILS=$HOME/.local/state/brain/nap-fails
mkdir -p $HOME/logs/brain $HOME/.local/state/brain
if [[ -f "$LOG" ]] && [[ $(wc -c <"$LOG") -gt 2000000 ]]; then tail -c 500000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
OUT=$(/usr/bin/python3 "$BRAIN" nap 2>&1); RC=$?
echo "$(date -Is) rc=$RC $(echo "$OUT" | tail -1)" >> "$LOG"
if [[ $RC -eq 0 ]]; then echo 0 > "$FAILS"; exit 0; fi
N=$(( $(cat "$FAILS" 2>/dev/null || echo 0) + 1 )); echo "$N" > "$FAILS"
if [[ $N -eq 3 ]]; then
  "$ALERT" --channel page --plain "❌ brain nap failed 3 times in a row $(date -Is): $(echo "$OUT" | tail -2) · log $LOG" >/dev/null 2>&1 || true
fi
exit "$RC"
