"""Insert original pictures at the cursor, leaving no sentinel in the model input."""

from __future__ import annotations
from functools import cached_property
from io import BytesIO
from PIL import Image

from . import stream_canvas_desk as chunks
from .stream_folio import Folio


MAX_INSERTIONS = 16


def join(fields, make_text):
    """Interleave typed spans and framed, unlabelled pixels. Empty spans have no width."""
    if (
        not isinstance(fields, list)
        or len(fields) % 2 != 1
        or not 3 <= len(fields) <= 2 * MAX_INSERTIONS + 1
    ):
        raise ValueError("Use one to sixteen image runs between typed fields.")
    if any(not isinstance(t, str) for t in fields[::2]) or sum(map(len, fields[::2])) > chunks.SLOTS:
        raise ValueError("Supply at most 768 typed positions.")
    cells = []
    extents = []
    area = 0
    for i, item in enumerate(fields):
        start = len(cells)
        if i % 2:
            page = chunks.receive(item)
        elif item:
            page = chunks.valid(make_text(item))
        else:
            extents.append((start, start))
            continue
        area += sum(g.width * g.height for g in page.cells)
        if area > chunks.AREA or len(cells) + len(page) > chunks.SLOTS:
            raise ValueError("The combined turn exceeds 768 positions or two megapixels.")
        cells.extend(page.cells)
        extents.append((start, len(cells)))
    return chunks.valid(Folio(tuple(cells))), extents


class Splicer:
    """Images enter here. Subsequent edits can move them without rescanning their contents."""

    def __init__(self, joint, layer=None):
        self.joint = joint
        self._layer = layer

    @cached_property
    def layer(self):
        if self._layer is not None:
            return self._layer
        from .stream_auto_input import load

        return load()

    @cached_property
    def printed(self):
        from .stream_shaping import Shaper

        return Shaper()

    def text(self, s, kind):
        if kind == "shape":
            return self.printed(s).cells
        return self.joint.alphabet.spelling.render(s.encode())

    def weave(self, obj):
        chunks.only(obj, "fields", "kind")
        kind = obj["kind"]
        if kind not in ("type", "shape"):
            raise ValueError("Unknown writing style.")
        page, extents = join(obj["fields"], lambda s: self.text(s, kind))
        return dict(page=chunks.package(page), spans=extents)

    def photograph(self, obj):
        chunks.only(obj, "file", "kind")
        if obj["kind"] != "photo":
            raise ValueError("Expected an image.")
        b = chunks.raw(obj["file"], 10 << 20)
        with Image.open(BytesIO(b)) as f:
            if f.width * f.height > chunks.AREA or getattr(f, "n_frames", 1) != 1:
                raise ValueError("Use a single photograph up to two megapixels.")
        part = self.layer.inspect(b)
        note = part.index[0]
        return dict(
            page=chunks.package(part.visual),
            capture={
                k: note[k]
                for k in (
                    "source",
                    "mode",
                    "turns",
                    "skew",
                    "size",
                    "boxes",
                    "origins",
                    "whole_probability",
                    "whole_threshold",
                    "whole_crossings",
                    "whole_limit",
                    "whole_veto",
                )
                if k in note
            },
        )

    def handle(self, obj):
        if obj.get("step") == "weave":
            return self.weave(obj)
        if obj.get("step") == "photo":
            return self.photograph(obj)
        raise ValueError("Unknown input operation.")
