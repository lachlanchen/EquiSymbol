#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
run=.local/native-glyph-v1
for phase in base candidate; do
    if [[ "$phase" == base ]]; then model="$run/terminal"; else model="$run/dialogue/terminal"; fi
    output="$run/public-qa-$phase"
    if [[ ! -f "$output/result.json" ]]; then
        "$py" -u -m research.native_public_qa "$model" "$output"
    fi
    "$py" -u -m research.native_public_qa_screened "$output"
done
exec "$py" -u -m research.collect_native_release
