"""Join the visual reading to a local language model without losing unknown ink.

This is the lexical answer path. A source with unlabelled cells can still
condition the language model through its vision encoder. For output containing
a reference back to the actual pixels, use the separate illustrated writer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from PIL import Image

from .stream_folio import Folio
from .stream_partner import Plane
from .stream_page_language import PageLanguage

VIEWS = ("reading", "photo", "combined")
MAX_PLANE = 2048
MAX_CELLS = 4096


def windows(unknown, capacity, *, width=MAX_PLANE):
    """Cover the unidentified positions with minimum total visible span.

    Score a last window from u[j] to u[i] by the previous cost at j plus
    u[i]+1-u[j]. Its varying part, previous[j]-u[j], has a sliding minimum.
    Equal values prefer earlier cuts. Empty windows cost nothing. O(bn) time
    for at most b planes over n unlabelled cells.
    """
    marks = tuple(unknown)
    n = len(marks)
    if (
        not isinstance(capacity, int)
        or isinstance(capacity, bool)
        or not 0 <= capacity <= 8
        or not isinstance(width, int)
        or isinstance(width, bool)
        or width <= 0
    ):
        raise ValueError("Invalid image budget")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or x < 0 or (i and marks[i - 1] >= x)
        for i, x in enumerate(marks)
    ):
        raise ValueError("Need ordered unique positions")
    if n == 0:
        return ()
    prior = [0] + [None] * n
    via = []
    for _ in range(capacity):
        best = prior.copy()
        ends = [None] * (n + 1)
        minima = deque()
        for i, x in enumerate(marks):
            if prior[i] is not None:
                val = prior[i] - x
                while minima and minima[-1][0] > val:
                    minima.pop()
                minima.append((val, i))
            while minima and marks[minima[0][1]] + width <= x:
                minima.popleft()
            if minima:
                cost = x + 1 + minima[0][0]
                if best[i + 1] is None or cost < best[i + 1]:
                    best[i + 1] = cost
                    ends[i + 1] = minima[0][1]
        via.append(ends)
        prior = best
        if prior[n] == n:
            break
    if prior[n] is None:
        raise ValueError("Too many visual pieces for this page")
    spans = []
    i = n
    for cuts in reversed(via):
        j = cuts[i]
        if j is not None:
            spans.append((marks[j], marks[i - 1] + 1))
            i = j
    if i or sum(b - a for a, b in spans) != prior[n]:
        raise ArithmeticError("Incomplete picture partition")
    return tuple(reversed(spans))


@dataclass(frozen=True)
class Input:
    pieces: tuple
    channel: str
    stamp: str
    unknown: tuple
    spans: tuple
    photo: str | None
    positions: int

    def describe(self):
        return dict(
            channel=self.channel,
            stream=self.stamp,
            unknown=self.unknown,
            spans=self.spans,
            photo=self.photo,
            positions=self.positions,
            covered=sum(y - x for x, y in self.spans),
            planes=[v.description() for v in self.pieces if isinstance(v, Plane)],
        )

    def prepare(self, model: PageLanguage, *, history=()):
        return model.partner.make(self.pieces, history=history)


def compose(joint, stream: Folio, mode="reading", image=None):
    """Read the physical carrier. Ignore names and provisional labels.

    The caller supplies a framed stream, containing only the question for a
    photograph-only comparison. Every unknown rectangle keeps its own position.
    If two are combined the intervening known letters are also sent visually.
    """
    full = mode in ("photo", "combined")
    if mode not in VIEWS or full != (image is not None):
        raise ValueError("Select a reading, one original photo, or both")
    if not isinstance(stream, Folio):
        raise ValueError("Supply the glyph stream")
    if not 1 <= len(stream) <= 16368:
        raise ValueError("Need a question or a shorter stream")
    pieces = []
    stamp = None
    if full:
        if not isinstance(image, bytes) or len(image) > 32 << 20:
            raise ValueError("Upload a page up to 32 MiB")
        with Image.open(BytesIO(image)) as im:
            pieces.append(Plane.photo(im))
        stamp = sha256(image).hexdigest()
    restored = joint.read(joint.encode(stream)).cells
    if restored.strip_labels() != stream.strip_labels():
        raise ArithmeticError("Source changed in the equal-symbol channel")
    values = tuple(joint.known(g) for g in restored.cells)
    unknown = tuple(i for i, x in enumerate(values) if x is None)
    if mode == "photo" and unknown:
        raise ValueError("Photo-only mode takes an encoded question")
    spans = windows(unknown, 8 - len(pieces))
    first = 0
    for a, b in spans:
        if first < a:
            pieces.append("".join(values[first:a]))
        part = Folio(restored.cells[a:b])
        pieces.append(Plane.folio(part, columns=32 if len(part) > 512 else 16))
        first = b
    if first < len(values):
        pieces.append("".join(values[first:]))
    positions = sum(p.length for p in pieces if isinstance(p, Plane))
    if positions > MAX_CELLS:
        raise ValueError("Use a shorter visual passage")
    if not any(isinstance(p, Plane) or p.strip() for p in pieces):
        raise ValueError("No visible content")
    return Input(tuple(pieces), mode, restored.fingerprint, unknown, spans, stamp, positions)


def framed(joint, page, prompt, task, mode="reading", image=None):
    from .stream_reading_desk import prompt_page

    if mode == "photo":
        if task == "ask" and not prompt:
            raise ValueError("Include a question for a photograph")
        page = Folio(())
    return compose(joint, prompt_page(joint, page, prompt, task), mode, image)
