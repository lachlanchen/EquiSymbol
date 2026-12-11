#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
run=.local/native-glyph-v1
# Stage selection precedes both independent public benchmarks.
test -f "$run/dialogue/preferred.json"
test -f "$run/source-copy/selection.json"
test -f "$run/parallel/selection.json"
"$py" -um research.collect_native_release
"$py" -um research.native_final_evaluation
