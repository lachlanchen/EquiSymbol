"""Read a page into the physical cells seen by the native language reader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from radial.stream_folio import Folio
from .linked_question import marks


@dataclass(frozen=True)
class Pair:
    observed: Folio
    proposed: Folio
    photo: object | None = None

    def __post_init__(self):
        if not 0 < len(self.observed) == len(self.proposed) <= 4096:
            raise ValueError("The two readings must share one set of positions")

    @property
    def changed(self):
        return [
            i
            for i, (a, b) in enumerate(
                zip(self.observed.cells, self.proposed.cells, strict=True)
            )
            if a != b
        ]


def read(kind: str, original, camera: Callable) -> Pair:
    """Use the original cuts when a caller supplied a stream. Load the eye only for uncut ink."""
    if kind == "tokens":
        original = original.text
    if kind in ("text", "tokens", "glyphs"):
        run = marks(original, limit=4096)
        return Pair(run, run)
    if kind not in ("paired", "image"):
        raise ValueError("Unsupported visual input")
    if kind == "paired":
        observation = original
    else:
        from .stream_camera import observe

        observation = observe(camera(), original)
    return Pair(observation.source, observation.visual, observation)


def concordance(planes):
    """Assign the same local address iff two nonwhite crops match after trimming.

    Applications get small integer arrays, never a quadratic list of pairs.
    Keys are the complete pixel arrays including their dimensions. The address
    space only lives for this page. It is independent of any spelling.
    """
    from PIL import ImageChops

    seen = {}
    out = {}
    area = 0
    for name, (paper, boxes) in planes:
        im = ImageChops.invert(paper.convert("RGBA"))
        indices = []
        for x, y, r, b in boxes:
            if not (0 <= x <= r <= im.width and 0 <= y <= b <= im.height):
                raise ValueError("Glyph box outside the verified picture")
            area += (b - y) * (r - x)
            if area > 32 << 20:
                return {}
            mark = im.crop((x, y, r, b))
            cuts = mark.getbbox(alpha_only=False)
            if cuts is None:
                indices.append(0)
            else:
                pixels = mark.crop(cuts)
                key = pixels.size, pixels.tobytes()
                indices.append(seen.setdefault(key, len(seen) + 1))
        out[name] = indices
    return out
