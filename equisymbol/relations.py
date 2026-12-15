"""Match measured pictures using the compact relation-trained encoder."""

from radial.ilm.compact_lookup import VisualIndex, optical
from radial.ilm.miniature import load_encoder
from radial.ilm.alphabet import Gate, Alignment, Hit
from radial.ilm.relations import relation
from .alphabet import ROOT

__all__ = ["VisualIndex", "encoder", "alphabet", "Gate", "Hit", "Alignment", "optical", "relation"]

DEFAULT = (
    ROOT / "models/glyph-stream/impressions/relations/604223-native.safetensors",
    "ce6118d24c41b09f355bba247ad052786d140bd8bdfc4787078ff1674b6e8b12",
)


def encoder(checkpoint=None, *, device="cpu", fold=False):
    """Restore the first registered seed, or an explicit (file, SHA-256) pair."""
    if checkpoint is None:
        checkpoint = DEFAULT
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) != 2 or not isinstance(fold, bool):
        raise TypeError("Use a file and digest pair and a boolean fold flag")
    return load_encoder(*checkpoint, device=device, fold=fold)


def alphabet(reference, *alternates, checkpoint=None, device="cpu", fold=False, batch=256):
    """Make an optional named or entirely anonymous, open visual alphabet."""
    return VisualIndex(
        encoder(checkpoint, device=device, fold=fold), reference, *alternates, batch=batch
    )
