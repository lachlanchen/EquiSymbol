"""Find ILM in a submodule checkout or a side-by-side workspace."""
import os
from pathlib import Path

def ilm_root():
    root = Path(__file__).resolve().parents[1]
    explicit = os.environ.get("EQUISYMBOL_ILM_ROOT")
    candidates = [Path(explicit)] if explicit else [root.parent, root.parent/"ImagizedLanguageModel"]
    for p in candidates:
        if (p/"docs/first-imagized-language-model-goal.md").is_file():
            return p
    raise FileNotFoundError("Set EQUISYMBOL_ILM_ROOT to the ILM checkout containing the source corpora")


def raw_root():
    try:
        return ilm_root() / "data/raw"
    except FileNotFoundError:
        if os.environ.get("EQUISYMBOL_ILM_ROOT"):
            raise
        return Path(".local/multimodal/raw")


def gpu_lock():
    try:
        folder = ilm_root() / "artifacts"
    except FileNotFoundError:
        if os.environ.get("EQUISYMBOL_ILM_ROOT"):
            raise
        folder = Path(".local/multimodal")
    folder.mkdir(parents=True,exist_ok=True)
    return folder / "ilm_gpu0.lock"
