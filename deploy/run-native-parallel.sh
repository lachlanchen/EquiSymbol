#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
export EQUISYMBOL_TRAIN_GPU="${EQUISYMBOL_TRAIN_GPU:-1}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=uuid --format=csv,noheader)"
run=.local/native-glyph-v1/parallel
if [[ ! -f "$run/fit.json" ]]; then
    free_mib=$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free_mib >= 8500 )) || exit 75
    "$py" -u -m research.train_native_parallel
fi
[[ -f "$run/fit.json" ]] || exit 0
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
if [[ ! -f "$run/selection.json" ]]; then "$py" -u -m research.assess_native_parallel; fi
"$py" -u -m research.collect_native_parallel
