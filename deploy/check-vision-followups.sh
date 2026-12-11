#!/usr/bin/env bash
# Run the two optical follow-ups after the conventional result, one lease at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python_bin=${EQUISYMBOL_PYTHON:-python}
while [[ ! -s evidence/multimodal/attention-control/result.json ]]; do sleep 20; done
"$python_bin" -u -m research.vision_batch_study
"$python_bin" -u -m research.vision_retention_score
"$python_bin" paper/visual-language/build.py
