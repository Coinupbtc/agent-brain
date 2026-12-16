#!/usr/bin/env bash
# Install agent-brain locally (stdlib Python 3.10+, zero external dependencies).
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
mkdir -p "$BIN_DIR" "$REPO_DIR/data"
chmod +x "$REPO_DIR/brain" "$REPO_DIR"/bin/*.sh 2>/dev/null || true
ln -sf "$REPO_DIR/brain" "$BIN_DIR/brain"

if [[ "${1:-}" == "--claude-hook" ]]; then
  python3 "$REPO_DIR/hooks/install_claude_hook.py"
fi

echo "Installed: $BIN_DIR/brain -> $REPO_DIR/brain"
echo "Run ./demo.sh for an isolated 3-second walkthrough, or:"
echo "  brain remember 'Production API runs on port 8080' --topic ops"
echo "  brain recall 'production port'"
