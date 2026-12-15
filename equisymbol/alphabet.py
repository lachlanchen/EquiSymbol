"""An optional visual alphabet. Install the learn extra to use this module.

A match relates two input locations. Only the supplied alphabet can give
a location a reading. Keep the alignment if you need the original image.
"""

from pathlib import Path

from radial.ilm.alphabet import Alignment, Alphabet, Hit, Gate
from radial.ilm.mark_encoder import load_encoder, project
from radial.ilm.impressions import mask

__all__ = ["Alphabet", "Alignment", "Gate", "Hit", "alphabet", "encoder", "project", "mask"]

BASE = Path(__file__).resolve().parent
ROOT = BASE if (BASE / "radial").is_dir() else BASE.parent
DEFAULT = None


def encoder(checkpoint=None, *, device="cpu"):
    """Restore a local surface metric. A checkpoint is a file and its SHA-256."""
    import torch

    if checkpoint is None:
        if DEFAULT is None:
            raise ValueError("Pass a trained (file, digest) pair")
        checkpoint = DEFAULT
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 2:
        raise TypeError("Supply (file, sha256)")
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        return load_encoder(*checkpoint, device=device)


def alphabet(reference, *variants, checkpoint=None, device="cpu", compact=False, batch=256):
    """One column per address. Supply optional alternative impressions in order."""
    return Alphabet(
        encoder(checkpoint, device=device), reference, *variants, compact=compact, batch=batch
    )
