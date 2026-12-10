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
