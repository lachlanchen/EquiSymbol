#!/usr/bin/env bash
set -euo pipefail
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
run=.local/multimodal/long-vision-v1
gpu="${EQUISYMBOL_TRAIN_GPU:-1}"
# The shared workstation may come up with fewer GPUs or another job already resident.
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( memory < 12288 )); then
    echo "Waiting for 12 GiB free on GPU $gpu"
    exit 75
fi
export CUDA_VISIBLE_DEVICES="$uuid"
if [[ ! -f "$run/data.json" ]]; then
    "$py" -m research.long_vision_data
fi
if ! "$py" -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);sys.exit(not(p.is_file() and json.loads(p.read_bytes())["complete"]))' "$run/exit.json"; then
    curriculum=()
    if [[ -f "$run/edition-clauses/seal.json" ]]; then curriculum+=(--edition-clauses); fi
    "$py" -u -m research.train_long_vision --gpu "$gpu" "${curriculum[@]}"
fi
if "$py" -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$run/exit.json"; then
    "$py" -u -m research.long_vision_review assess --gpu "$gpu"
fi
