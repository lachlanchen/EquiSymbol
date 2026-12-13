"""Answer from a physical reading, a photograph, or the two together.

The partner only sees the requested inputs. All text enters through a glyph
surface. Its score law is resolved one optical edge at a time, delimited, and
read back through the same equal-distance channel as the interactive pen.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from PIL import Image
from io import BytesIO

import numpy as np
import torch

from .stream_partner import Partner, Plane, OPEN, CLOSE, LIMIT, STOPS
from .stream_folio import Folio
from .stream_tape import Joint
from .stream_visible_law import Index, START


@dataclass(frozen=True)
class Mark:
    """A delimited piece of ink, without the cost of a conditional menu."""

    surface: Folio
    boundary: str


def maximum_path(book, law):
    """Propagate a maximum level set through the tree in native tie order.

    For *path* decoding an edge can win only if its subtree reaches the
    current maximum. At a tie the full menu uses the first such edge in
    stable input order. After taking that edge, at least one maximum path
    survives. Therefore lower mass paths can never win below it. This does
    not apply to sum decoding, intervention, or providing branch log masses.
    """
    if book.local or law.shape != book.roots.shape or not np.isfinite(level := law.max()):
        raise ValueError("Expected a finite maximum on the lexical tree")
    eligible = law == level
    labels = book.roots[eligible]
    offsets = book.index.offset[eligible]
    cells = []
    while True:
        # Choose an outgoing mark, never a value from the token table.
        event = int(labels[0])
        edge = book.edge(event)
        if event < START:
            return Mark(Folio(tuple(cells)), edge.boundary)
        cells.append(edge.cell)
        if len(labels) > 1:
            offsets = offsets[labels == event]
        labels = book.index.path[offsets + len(cells)]


def measured_path(book, law, stats):
    """Compare both walks at exactly the same state, no extra network call."""
    t = perf_counter()
    if stats.get("steps", 0) % 2:
        exact = book.walk(law, "path")
        split = perf_counter()
        fast = maximum_path(book, law)
        slow_time, fast_time = split - t, perf_counter() - split
    else:
        fast = maximum_path(book, law)
        split = perf_counter()
        exact = book.walk(law, "path")
        fast_time, slow_time = split - t, perf_counter() - split
    if fast.surface.fingerprint != exact.surface.fingerprint or fast.boundary != exact.boundary:
        raise ArithmeticError("Different pixel trajectory or boundary")
    for key, value in (("steps", 1), ("fast", fast_time), ("menu", slow_time)):
        stats[key] = stats.get(key, 0) + value
    return fast


@dataclass(frozen=True)
class Completion:
    strokes: tuple
    feedback: tuple[int, ...]
    reading: Folio
    text: str | None
    stop: str


def inputs(partner, question, image=None, *, history=()):
    """A bitmap precedes any supplied text. Only encoded image bytes are accepted."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Write a question")
    pieces = []
    if image is not None:
        if not isinstance(image, bytes) or len(image) > 32 << 20:
            raise ValueError("Expected image data up to 32 MiB")
        with Image.open(BytesIO(image)) as im:
            pieces.append(Plane.photo(im))
    pieces.append(question)
    return partner.make(pieces, history=history)


def read_ink(book, strokes, feedback):
    """Prompt controls are never interpreted as words on the output path."""
    plain = book.render(strokes)
    try:
        text = book.index.joint.alphabet.spelling.bytes(plain).decode("utf-8")
    except UnicodeDecodeError:
        text = None
    status = "eos" if feedback[-1] in book.index.stops else "cap"
    return Completion(tuple(strokes), tuple(feedback), plain, text, status)


class PageLanguage:
    def __init__(self, partner):
        if partner.basis != "direct":
            raise ValueError("Requires the frozen output table")
        self.partner = partner
        self.index = Index(Joint(partner.channel.alphabet), STOPS)
        self.book = self.index.book()

    @classmethod
    def load(cls, tiles, device="cuda"):
        return cls(Partner.load(tiles, device=device))

    def prepare(self, question, image=None, *, history=()):
        return inputs(self.partner, question, image, history=history)

    def answer(self, question, image=None, *, history=(), **kwargs):
        return self.generate(self.prepare(question, image, history=history), **kwargs)

    @torch.inference_mode()
    def generate(self, q, *, limit=192, show=None, compare=None, exhaustive=False):
        """Emit every cell before converting the completed piece to its feedback address."""
        p = self.partner
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= 1024
            or len(q.ids) + limit > LIMIT
        ):
            raise ValueError("Prompt and reply exceed the model window")
        if exhaustive and compare is not None:
            raise ValueError("Choose one control")
        strokes = []
        feedback = []
        with p.guard:
            state = p._inputs(q)
            for i in range(limit):
                out = p.net.model(return_dict=True, use_cache=True, **state)
                logits = p.net.lm_head(out.last_hidden_state[:, -1])[:, : CLOSE + 1].float()
                logits[:, OPEN] = -torch.inf
                law = self.book.law(logits[0].cpu().numpy())
                if compare is not None:
                    mark = measured_path(self.book, law, compare)
                elif exhaustive:
                    mark = self.book.walk(law, "path")
                else:
                    mark = maximum_path(self.book, law)
                strokes.append(mark)
                if show is not None:
                    show(i, mark)
                value = self.book.receive(mark)
                feedback.append(value)
                if value in STOPS:
                    break
                state = dict(
                    input_ids=state["input_ids"].new_tensor([[value]]),
                    cache_position=state["cache_position"][-1:] + 1,
                    attention_mask=state["attention_mask"].new_ones(1, len(q.ids) + i + 1),
                    past_key_values=out.past_key_values,
                )
        return read_ink(self.book, strokes, feedback)
