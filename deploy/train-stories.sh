#!/usr/bin/env bash
# Run from the repository root inside tmux. CUDA_VISIBLE_DEVICES must identify one available GPU.
set -euo pipefail
case "${1:-}" in
  -h|--help) echo "Usage: bash deploy/train-stories.sh [--with-controls]"; exit 0 ;;
  ""|--with-controls) ;;
  *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo "Expected at most one option" >&2; exit 2; }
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

if [[ "${1:-}" == --with-controls ]]; then
  python -m research.extended.external_assets
  python -u -m research.extended.external_eval
  python -u -m research.extended.capacity
  python -m research.extended.factors --device cuda
fi
