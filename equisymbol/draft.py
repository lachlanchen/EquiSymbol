"""One editable image for a page and the visible writer history.

The roles and run lengths are visible rails in the gutter. Everything else
is ordinary RGBA ink. A saved draft records no claims about its provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import struct
import zlib

import numpy as np
from PIL import Image

from radial import stream_folio as frame
from radial.stream_folio import Glyph, Folio
from .continuation import History


# question, source, stamp, new strip, same strip, lookup, field
BARS = (
    (49, 86, 170, 255),
    (204, 143, 25, 255),
    (190, 71, 35, 255),
    (10, 105, 80, 255),
    (107, 191, 156, 255),
    (131, 65, 166, 255),
    (60, 64, 63, 255),
)
SIGN = (*BARS, BARS[0])
MAX = 960
MAX_BYTES = 24 * 1024 * 1024


def _glyph(color):
    return Glyph(3, 3, bytes(color) * 9)


def _page(field):
    if not isinstance(field, Folio) or not len(field):
        raise ValueError("Use a nonempty folio")
    return field.strip_labels()


def _pixels(png):
    # The exchange profile admits no ancillary metadata. Python and the
    # browser both decode the same unassociated RGBA bytes.
    if not isinstance(png, bytes) or len(png) > MAX_BYTES or not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Use a draft PNG up to 24 MiB")
    pos = 8
    seen = 0
    end = False
    while pos + 12 <= len(png):
        n, key = struct.unpack_from(">I4s", png, pos)
        stop = pos + 12 + n
        if (
            stop > len(png)
            or seen >= 4096
            or struct.unpack_from(">I", png, stop - 4)[0] != zlib.crc32(png[pos + 4 : stop - 4])
        ):
            raise ValueError("Damaged draft PNG")
        if not seen:
            if key != b"IHDR" or n != 13 or png[24:29] != bytes((8, 6, 0, 0, 0)):
                raise ValueError("Use noninterlaced 8-bit RGBA")
            w, h = struct.unpack_from(">II", png, 16)
            if not frame.size_ok(w, h) or min(w, h) < 10 or w * h > 5000000:
                raise ValueError("Page outside the portable size limits")
        elif key == b"IEND" and n == 0 and seen >= 2:
            end = stop == len(png)
            break
        elif key != b"IDAT":
            raise ValueError("Use only the header, pixel data and end chunks")
        seen += 1
        pos = stop
    if not end:
        raise ValueError("Incomplete PNG or data after the end marker")
    try:
        with Image.open(BytesIO(png)) as pic:
            return np.array(pic)
    except OSError as e:
        raise ValueError("Could not decode draft pixels") from e


@dataclass(frozen=True)
class Draft:
    """A question, optional evidence and a prefix. A halt never feeds back."""

    question: Folio
    source: Folio | None = None
    history: History = History()

    def __post_init__(self):
        object.__setattr__(self, "question", _page(self.question))
        if self.source is not None:
            object.__setattr__(self, "source", _page(self.source))
        if not isinstance(self.history, History) or len(self.history.events) > 256:
            raise ValueError("Use up to 256 events")
        tiles, _ = self._parts()
        if len(tiles) > MAX or any(max(c.width, c.height) > 128 for c in tiles):
            raise ValueError("Use up to 960 tiles, each at most 128 by 128")

    @classmethod
    def from_response(cls, result, *, previous=None, through=None):
        """Capture the working inputs to a direct call. Supply a prior when resuming."""
        r = result.reply
        prior = History() if previous is None else previous
        if (
            result.visit is not None
            or r is None
            or not isinstance(prior, History)
            or not isinstance(r.trace, dict)
            or r.trace.get("prior") != len(prior.events)
            or "focus" in r.trace
        ):
            raise ValueError("Use the original direct writer call and its complete visible prefix")
        h = prior.extend(r)
        return cls(
            result.question.working.visual,
            None if result.source is None else result.source.working.visual,
            h if through is None else h.through(through),
        )

    def through(self, decisions):
        return replace(self, history=self.history.through(decisions))

    def resume(self, pen, *, maximum=None, **options):
        """Write a fresh suffix. A change of weights or arithmetic can change the answer."""
        if maximum is None:
            maximum = min(64, 256 - len(self.history.events))
        if (
            isinstance(maximum, bool)
            or not isinstance(maximum, int)
            or not 1 <= maximum <= 256 - len(self.history.events)
        ):
            raise ValueError("Allow one or more new steps within the 256-step budget")
        return pen.write(self.question, self.source, history=self.history, maximum=maximum, **options)

    def _parts(self):
        tiles = list(self.question.cells)
        rails = [0] * len(tiles)
        if self.source is not None:
            tiles.extend(self.source.cells)
            rails.extend([1] * len(self.source))
        cursor = 0
        for e in self.history.events:
            if e in ("lookup", "field"):
                flag = 5 if e == "lookup" else 6
                tiles.append(_glyph(BARS[flag]))
                rails.append(flag)
                continue
            n = 1 if e == "stamp" else e
            tiles.extend(self.history.visual.cells[cursor : cursor + n])
            rails.append(2 if e == "stamp" else 3)
            rails.extend([4] * (n - 1))
            cursor += n
        return tuple(tiles), rails

    def png(self, *, columns=16):
        """Encode a fresh frame. No text chunks, scores or visual guesses."""
        if isinstance(columns, bool) or not isinstance(columns, int) or not 1 <= columns <= 256:
            raise ValueError("Use 1 to 256 columns")
        tiles, rails = self._parts()
        cols = min(len(tiles), columns)
        dx = max(t.width for t in tiles) + 4
        dy = max(t.height for t in tiles) + 4
        if (5 + cols * dx) * (5 + ((len(tiles) + cols - 1) // cols) * dy) > 5_000_000:
            raise ValueError("Use a draft up to five megapixels")
        image = frame._frame(tiles, cols)
        image[2, : len(SIGN)] = SIGN
        for n, k in enumerate(rails):
            x, y = 4 + (n % cols) * dx, 4 + (n // cols) * dy
            image[y + 1, x + 1 : x + dx - 1] = BARS[k]
        return frame.png(Image.fromarray(image))

    @classmethod
    def load(cls, png):
        data = _pixels(png)
        if not np.array_equal(data[2, : len(SIGN)], SIGN):
            raise ValueError("This is not a visual draft")
        data[2, : len(SIGN)] = 255
        dx, nx = frame._ruler(data[0])
        dy, ny = frame._ruler(data[:, 0])
        if nx > 256 or nx * (ny - 1) >= MAX or max(dx, dy) > 132:
            raise ValueError("Page outside the portable frame limits")
        labels = []
        for i in range(nx * ny):
            x, y = 4 + (i % nx) * dx, 4 + (i // nx) * dy
            if not np.array_equal(data[y, x], frame.JOINT):
                break
            rail = data[y + 1, x + 1 : x + dx - 1]
            color = tuple(map(int, rail[0]))
            if color not in BARS or not np.all(rail == color) or i >= MAX:
                raise ValueError("Broken role bar")
            labels.append(BARS.index(color))
            rail[:] = 255
        tiles = Folio.read(Image.fromarray(data))
        return cls._parse(tiles, labels)

    @classmethod
    def _parse(cls, tiles, labels):
        question, source, answers, events = [], [], [], []
        for g, k in zip(tiles.cells, labels, strict=True):
            if k == 0 and not source and not events:
                question.append(g)
            elif k == 1 and not events:
                source.append(g)
            elif k == 2 or k == 3:
                events.append("stamp" if k == 2 else 1)
                answers.append(g)
            elif k == 4 and events and isinstance(events[-1], int):
                events[-1] += 1
                answers.append(g)
            elif k in (5, 6) and g == _glyph(BARS[k]):
                events.append("lookup" if k == 5 else "field")
            else:
                raise ValueError("Unexpected field, strip continuation or control ink")
        return cls(
            Folio(tuple(question)),
            Folio(tuple(source)) if source else None,
            History(Folio(tuple(answers)), tuple(events)),
        )
