#!/usr/bin/env bash
# Launches the optimizer UI in a tmux session 'cuda-opt'.
# Usage:
#   ./start.sh           # shared: build the frontend, the backend serves it on :8003
#   ./start.sh --no-host # development: backend + Vite dev server (HMR) on localhost:5003
#
# Shared mode runs no Vite process: the backend serves frontend/dist as static files,
# so nothing watches the source tree and nothing keeps a websocket open to the browsers
# that have the page loaded. A frontend edit shows up after the next ./start.sh (or
# `npm run build` in frontend/ and a browser reload).
#
# Backend stdout+stderr go to ./server.log; tail -f to follow. In shared mode that log
# also carries every page and asset request.
# Switch panes: Ctrl-b n / Ctrl-b p. Detach: Ctrl-b d. Reattach: tmux attach -t cuda-opt.
set -euo pipefail

DEV=0
[[ "${1:-}" == "--no-host" ]] && DEV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="cuda-opt"

if [[ "$DEV" == 0 ]]; then
  # Before the old session is killed: a build that fails leaves it running.
  echo "Building the frontend..."
  (cd "$SCRIPT_DIR/frontend" && npm run build)
fi

tmux kill-session -t "$SESSION" 2>/dev/null || true

tmux new-session -d -s "$SESSION" -n backend -c "$SCRIPT_DIR" \
  'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate ktt && python server.py 2>&1 | tee server.log'

if [[ "$DEV" == 1 ]]; then
  tmux new-window -t "$SESSION" -n frontend -c "$SCRIPT_DIR/frontend" "npm run dev"
fi

tmux select-window -t "$SESSION":backend
tmux attach -t "$SESSION"
