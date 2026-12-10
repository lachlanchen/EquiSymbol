#!/usr/bin/env bash
# Start or reattach to the single persistent training window.
set -euo pipefail
project_dir=$(cd "$(dirname "$0")/.." && pwd)
session=equisymbol-train
window=vision-continual
cd "$project_dir"
if tmux list-windows -t "$session" -F '#{window_name}' 2>/dev/null | grep -Fxq "$window"; then
    exec tmux attach -t "$session:$window"
fi
: "${EQUISYMBOL_PYTHON:=$(command -v python)}"
: "${CUDA_VISIBLE_DEVICES:=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)}"
export EQUISYMBOL_PYTHON CUDA_VISIBLE_DEVICES
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
mkdir -p .local/multimodal
tmux has-session -t "$session" 2>/dev/null || tmux new-session -d -c "$project_dir" -s "$session"
tmux new-window -d -c "$project_dir" -t "$session" -n "$window" \
    -e "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" -e "DBUS_SESSION_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS" \
    -e "EQUISYMBOL_PYTHON=$EQUISYMBOL_PYTHON" -e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" \
    'set -o pipefail; systemd-run --user --scope --unit=equisymbol-vision-owner --property=MemoryMax=13G --property=MemorySwapMax=0 --property=CPUQuota=200% env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false "$EQUISYMBOL_PYTHON" -u -m research.vision_owner 2>&1 | tee -a .local/multimodal/owner.log'
printf 'Attach with tmux attach -t %s:%s\n' "$session" "$window"
