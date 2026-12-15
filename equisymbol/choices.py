"""Preserve the printed bank choice separately from the unaltered image."""

from radial.ilm.choices import GlyphBank, Size
from radial.ilm.language import Lens
from radial.ilm.focus import PageWriter

__all__ = ["GlyphBank", "Size", "writer", "chosen", "print_bank"]


def writer(folder=None, *, device="cpu", **options):
    """Return the Address writer with an explicitly enabled external choice record."""
    from radial.ilm.print_choice import ChoicePen, FOLDER

    return PageWriter(
        pen=ChoicePen(FOLDER if folder is None else folder, device=device), device=device, **options
    )


def print_bank(folder=None):
    """Decode generated choices using only the projection file and the images."""
    from safetensors import safe_open
    from pathlib import Path
    from radial.ilm.redraw import FOLDER, PAPER, asset
    from radial.ilm.print_choice import bank

    path = asset(Path(FOLDER if folder is None else folder).resolve(), "projection.safetensors", PAPER)
    with safe_open(path, framework="pt", device="cpu") as f:
        names = "".join(map(chr, f.get_tensor("codepoints").tolist()))
        return bank(f.get_tensor("palette"), names)


def chosen(reply, bank):
    """Resolve the recorded choices and attach lifted readings only when supplied.

    This is the identity the renderer selected. It may be an incorrect
    translation. It is also distinct from the second neural reading.
    """
    if not isinstance(reply.trace, dict) or "choices" not in reply.trace:
        raise ValueError("Expected an explicit choice record")
    names = bank.resolve(reply.visual, reply.trace["choices"])
    out = []
    for name, place, source in zip(names, reply.origin, reply.projection.cells, strict=True):
        if name is None and place["action"] == "lift":
            out.append(source)
        elif name is not None and place["action"] == "draw":
            label = name.decode("utf8")
            if len(label) != 1 or (source is not None and source != label):
                raise ValueError("Different print release")
            out.append(label)
        else:
            raise ValueError("Inconsistent print and lift ledger")
    return Lens(tuple(out))
