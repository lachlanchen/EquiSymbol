#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export EQUISYMBOL_TRAIN_GPU="${EQUISYMBOL_TRAIN_GPU:-1}"
free_mib=$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
(( free_mib >= 15500 )) || exit 75
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$EQUISYMBOL_TRAIN_GPU" --query-gpu=uuid --format=csv,noheader)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}" -u -m research.train_native_glyph
