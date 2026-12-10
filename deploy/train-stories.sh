#!/usr/bin/env bash
# Run from the repository root inside tmux. CUDA_VISIBLE_DEVICES must identify one available GPU.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Select the available physical GPU first}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m research.story.eval_assets
python -m research.extended.check
if [[ ! -s evidence/story/corpus.json || ! -s .local/story/train.u16 ]]; then
  python -m research.story.data
fi
if [[ ! -s evidence/extended/corpus.json || ! -s .local/extended/train.u16 ]]; then
  python -m research.extended.data
fi
python -u -m research.extended.train
python -u -m research.extended.evaluate
