#!/bin/bash
# brain nightly sleep — started by the night queue's standing job (~/.hermes/scripts/night-queue.d/brain-sleep.sh)
# via brain-sleep.service. Pages Discord #page on failure. Log: ~/logs/brain/sleep.log
set -euo pipefail
BRAIN=${BRAIN_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/brain
ALERT="${ALERT_CMD:-${BRAIN_ALERT_CMD:-true}}"  # overridable for failure-path tests
LOG=$HOME/logs/brain/sleep.log
mkdir -p $HOME/logs/brain
if [[ -f "$LOG" ]] && [[ $(wc -c <"$LOG") -gt 2000000 ]]; then tail -c 500000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
echo "===== $(date -Is) brain sleep start =====" >> "$LOG"
set +e
/usr/bin/python3 "$BRAIN" sleep --until "${BRAIN_SLEEP_UNTIL:-05:30}" --workers "${BRAIN_WORKERS:-3}" --max-items "${BRAIN_MAX_ITEMS:-0}" >> "$LOG" 2>&1
RC=$?
set -e
echo "===== $(date -Is) brain sleep end rc=$RC =====" >> "$LOG"
if [[ $RC -ne 0 ]]; then
  "$ALERT" --channel page --plain "❌ brain sleep failed rc=$RC $(date -Is)
$(tail -4 "$LOG")
Log: $LOG · state: ~/.local/state/brain/last-sleep.json" >/dev/null 2>&1 || true
  exit "$RC"
fi
