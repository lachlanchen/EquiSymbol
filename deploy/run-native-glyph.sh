#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
if test -f .local/native-glyph-v1/exit.json; then
    # A completed optimizer must remain byte-identical for a resumed dialogue stage.
    if "$py" -m research.native_terminal --check; then
        exit 0
    else
        status=$?
        (( status == 3 )) || exit "$status"
    fi
fi
export EQUISYMBOL_TRAIN_GPU="${EQUISYMBOL_TRAIN_GPU:-1}"
free_mib=$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
(( free_mib >= 15500 )) || exit 75
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=uuid --format=csv,noheader)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "$py" -u -m research.train_native_glyph
