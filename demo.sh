#!/usr/bin/env bash
# Isolated 3-second walkthrough in a temporary directory (touches nothing in your home folder).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DB="$(mktemp -d)"
trap 'rm -rf "$TMP_DB"' EXIT
export BRAIN_ROOT="$REPO_DIR"
export BRAIN_DATA="$TMP_DB"
export BRAIN_DB="$TMP_DB/brain.db"
export BRAIN_STATE="$TMP_DB/state"
export BRAIN_SOCKET="$TMP_DB/brain.sock"
export BRAIN_LLM_URL="http://127.0.0.1:1/offline"

echo "=== 1. Store dated facts & supersede an old one (works 100% offline!) ==="
FID=$("$REPO_DIR/brain" remember "Inference server runs on port 8889" --topic inference --why "Initial single-node bring-up" | tail -n 1)
"$REPO_DIR/brain" correct "$FID" "Inference server moved to port 8888 with TP4 ring" >/dev/null
"$REPO_DIR/brain" remember "Release gate requires 19/19 checks before shipping" --topic workflow --why "Prevent silent regression on headline scores" >/dev/null

echo ""
echo "=== 2. Recall across agents (with ⟲ supersede history!) ==="
"$REPO_DIR/brain" recall "what port does inference run on"

echo ""
echo "=== 3. Ask why a decision was made ==="
"$REPO_DIR/brain" why "release gate"
