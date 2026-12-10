#!/usr/bin/env bash
# Reproduce the registered comparisons serially after local adaptation has finished.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python_bin=${EQUISYMBOL_PYTHON:-python}
mkdir -p .local/multimodal
exec 9>.local/multimodal/assessment.lock
flock -n 9 || exit 0
book_digest=7587d89bbd94bed4fa289785256a4ec1ecb702d42bfbd45c928c907059be3334
while [[ ! -f "evidence/multimodal/rounds/$book_digest/result.json" ]]; do sleep 20; done
for source in research.vision_average_score research.vision_transfer research.vision_attention_control research.vision_readout_cost; do
    echo "$(date -Is) $source"
    "$python_bin" -u -m "$source"
done
"$python_bin" paper/visual-language/build.py
