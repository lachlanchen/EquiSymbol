"""Encode one illustrated record, keeping physical pictures separate from its text."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .stream_atlas import luminance
from .stream_edition import entry
from .stream_folio import Glyph
from .stream_local_words import Line


def printed(head, spelling):
    """Visible composite of the actual printed title. It has no supplied reading."""
    if not isinstance(head, str) or not 1 <= len(head) <= 96:
        raise ValueError("Expected a short title")
    cells = spelling.render(head.encode()).cells
    gray = np.concatenate([luminance(c) for c in cells], axis=1)
    return Glyph.from_image(Image.fromarray(np.pad(gray, 2, constant_values=255)))


def article(page, pictures):
    if pictures:
        return entry(page, pictures)
    return Line((page.text() + "\n", 0))
