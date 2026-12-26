"""Display and address real cells of a positioned photograph or an unlabelled answer."""

from __future__ import annotations

from PIL import Image

from radial.stream_folio import Folio, png
from .visual_dialogue import reading, workspace

WINDOW = 24
SELECT = 64


def checked_view(tab, msg):
    if msg.get("tab") != tab.token or msg.get("version") != tab.epoch:
        raise ValueError("The source has changed. Reopen the glyphs.")
    source = tab.slot.get("page")
    if not source or not len(source.glyphs):
        raise ValueError("No visible cells. Use the whole page instead.")
    if source.glyphs.fingerprint != msg.get("source"):
        raise ValueError("The selection belongs to another page")
    return source


def thumbnail(mark):
    image = mark.original()
    image.thumbnail((174, 94), Image.Resampling.LANCZOS)
    return workspace.encoded(png(image))


def window(source, start):
    n = len(source.glyphs)
    if not workspace.integer(start) or not 0 <= start < n:
        raise ValueError("Choose a visible group")
    items = []
    for k in range(start, min(n, start + WINDOW)):
        mark = source.glyphs.cells[k]
        p = None if source.positions is None else source.positions[k]
        items.append(
            dict(
                index=k,
                thumb=thumbnail(mark),
                shape=[mark.width, mark.height],
                digest=mark.digest,
                box=None if p is None else p.box,
            )
        )
    return dict(start=start, step=WINDOW, limit=SELECT, count=n, cells=items)


def select(source, indices):
    """The caller never supplies the selected pixels or the meaning of a crop."""
    if (
        not isinstance(indices, list)
        or not 1 <= len(indices) <= SELECT
        or any(
            not workspace.integer(i) or not 0 <= i < len(source.glyphs) for i in indices
        )
    ):
        raise ValueError("Select 1 to 64 visible cells in the order to read")
    result = reading.channel(
        Folio(tuple(source.glyphs.cells[i] for i in indices))
    ).glyphs
    packet = reading.Carrier.make(reading.lexicon(), result)
    if len(packet.payload) > 24 << 20:
        raise ValueError("The selected originals exceed the input budget")
    if reading.opaque(packet.payload) != result:
        raise ArithmeticError("The selection changed before re-entry")
    return dict(value=workspace.encoded(packet.payload), kind="glyphs")


def reply(tab, msg):
    source = checked_view(tab, msg)
    if msg["op"] == "browse_cells":
        payload = window(source, msg.get("start"))
    elif msg["op"] == "assemble":
        payload = dict(input=select(source, msg.get("indices")))
    else:
        raise ValueError("Unsupported selection")
    return tab.state() | payload
