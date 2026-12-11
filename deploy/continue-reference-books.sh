#!/usr/bin/env bash
# Train in an isolated checkout and evaluate before changing the active adapter.
set -euo pipefail
cd "$(dirname "$0")/.."
project_root=$PWD
python_bin=${EQUISYMBOL_PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
"$python_bin" -m research.vision_reference_books
gpu_lock=$("$python_bin" -c 'from research.vision_paths import gpu_lock; print(gpu_lock().resolve())')
exec 9>"$gpu_lock"
flock 9
stage=.local/multimodal/reference-book-stage
(
   cd "$stage"
   "$python_bin" -u -m research.train_vision_chat --manifest .local/multimodal/queue/reference-books.jsonl
)
cd "$project_root"
"$python_bin" -u -m research.vision_reference_evaluation
