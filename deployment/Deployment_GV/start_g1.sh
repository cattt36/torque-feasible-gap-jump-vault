#!/usr/bin/env bash
# Run ON THE ROBOT (unitree@192.168.123.164). Starts the real controller inside tmux session "gv"
# and attaches to it. Remote: Start = stand, X = 0.61 m jump, Y = 0.81 m vault, A = latched stop.
#
#   bash start_g1.sh            # auto-detect the 192.168.123.x interface
#   bash start_g1.sh eth0       # or name it
#
# Stop, from the gv window:      press d (damping) or q (damping, then exit)
# Stop, from another SSH shell:  tmux send-keys -t gv q      (normal stop + exit)
#                                tmux kill-session -t gv     (also damps for 0.5 s, saves logs, exits)
# Detach without stopping:       Ctrl+b then d          Re-attach: tmux attach -t gv
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
SESSION=gv

die() { printf '\n[start_g1] ERROR: %s\n\n' "$*" >&2; exit 1; }

command -v tmux >/dev/null || die "tmux not installed (sudo apt install tmux)"
if tmux has-session -t "$SESSION" 2>/dev/null; then
    die "tmux session '$SESSION' already exists — only one controller may run.
  Look at it:  tmux attach -t $SESSION
  End it:      tmux kill-session -t $SESSION"
fi

IFACE="${1:-$(ip -o -4 addr show | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}')}"
[[ -n "$IFACE" ]] || die "no interface with a 192.168.123.x address; pass it: bash start_g1.sh <iface>"
ip link show "$IFACE" >/dev/null 2>&1 || die "interface '$IFACE' not found (ip -br addr)"

PY="${GV_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$PY" ]] || die "Python environment missing: $PY"
"$PY" -c 'import unitree_sdk2py, mujoco, onnxruntime, torch' 2>/dev/null \
    || die "unitree_sdk2py / mujoco / onnxruntime / torch not importable with $PY"

mkdir -p logs
CONSOLE="logs/console_$(date +%Y%m%d_%H%M%S).log"
printf '[start_g1] interface %s, python %s\n[start_g1] console log %s\n' "$IFACE" "$PY" "$CONSOLE"

# The pane stays open after the program exits so the final summary can be read; press Enter to close.
tmux new-session -d -s "$SESSION" -x 200 -y 50 \
    "export GV_PYTHON='$PY' PYTHONUNBUFFERED=1; \
     bash run_sim2real.sh real '$IFACE' 2>&1 | tee '$CONSOLE'; \
     printf '\n[start_g1] program exited (%s). Press Enter to close this window.\n' \"\${PIPESTATUS[0]}\"; read -r"

if [[ -t 0 && -z "${TMUX:-}" ]]; then
    exec tmux attach -t "$SESSION"
fi
printf '[start_g1] started in background. Attach: tmux attach -t %s\n' "$SESSION"
