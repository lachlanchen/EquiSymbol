"""Recover the byte order of the original in-memory header after JSON storage."""

from .bundle import editor, digest


def ordered(update):
    blob, meta, tilt, expected, cut = update
    # The compiled worker was hashed before the public evidence serializer
    # sorted dictionary keys. Keep the exported executable exactly as tested.
    order = ("sha", "size", "raw", "base")
    if set(meta) != set(order):
        raise ValueError("Incomplete joint reader identity")
    layout = {k: meta[k] for k in order}
    if digest(editor(blob, layout, tilt)) != expected:
        raise ValueError("Reconstructed reader does not match its exported bytes")
    return blob, layout, tilt, expected, cut
