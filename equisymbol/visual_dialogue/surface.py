"""Take the mode of a visual path, read it back, then advance the model.

The lexical case only needs the tied maxima. Keep their ragged paths, not
a vocabulary argmax. The slower full conditional law remains available for
interventions. This selection does not sum alternative BPE histories.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from radial.ilm.tokens import lexicon
from radial.stream_actions import Alphabet
from radial.stream_folio import Folio
from radial.stream_tape import Joint
from radial.stream_visible_law import Index

from equisymbol.visible_reply import Carrier

STOPS = (151643, 151645)
CONTENT = 151643
SIZE = 151936


@dataclass(frozen=True)
class Stroke:
    surface: Folio
    boundary: str
    ties: int


@dataclass(frozen=True)
class Answer:
    decisions: tuple[Stroke, ...]
    feedback: tuple[int, ...]
    displayed: Carrier
    text: str | None
    stop: str

    @property
    def complete(self):
        return self.text is not None and self.stop in ("stop", "close")

    @property
    def raw(self):
        return Folio(tuple(g for step in self.decisions for g in step.surface.cells))

    def record(self):
        return dict(
            stop=self.stop,
            valid=self.complete,
            text=self.text,
            feedback=self.feedback,
            raw=self.raw.fingerprint,
            shapes=len(self.raw),
            visible=self.displayed.ink.fingerprint,
            size=len(self.displayed.ink),
            boundaries=[(s.boundary, len(s.surface), s.ties) for s in self.decisions],
            anonymous=len(self.displayed.unidentified),
        )


@lru_cache(maxsize=1)
def partner():
    spelling = lexicon().alphabet.spelling
    alphabet = Alphabet.qwen(spelling)
    assert len(alphabet.words) == CONTENT
    return Index(Joint(alphabet), STOPS)


class Surface:
    """Keep both the physical route and the rejoined strip, including invalid UTF-8."""

    def __init__(self, index=None, *, before_feedback=None, intervene=None):
        self.index = index or partner()
        self.book = self.index.book()
        self.before_feedback = before_feedback
        self.intervene = intervene
        self.path = []
        self.ids = []
        self.closed = False

    def propose(self, logits):
        base = self.index
        raw = np.asarray(logits)
        if raw.ndim != 1 or len(raw) <= base.stops[-1] or raw.dtype.kind != "f":
            raise ValueError("Expected a complete vector of language scores")
        # Internal roles are never legal output. Their values are irrelevant.
        valid = np.concatenate((raw[: base.joint.static], raw[list(base.stops)]))
        bound = valid.max()
        if not np.isfinite(bound):
            raise ValueError("No finite best answer")
        mask = valid == bound
        events = base.roots[mask]
        ties = len(events)
        if self.intervene is not None:
            words = np.full(base.stops[-1] + 1, -np.inf)
            words[: base.joint.static] = valid[: base.joint.static]
            words[list(base.stops)] = valid[base.joint.static :]
            z = self.book.walk(
                self.book.law(words),
                "path",
                lambda prefix, menu: self.intervene(len(self.path), prefix, menu),
            )
            return Stroke(z.surface, z.boundary, ties)
        # By induction the survivors are exactly the tied global maxima
        # starting with the marks already painted. Stable order resolves ties.
        offsets = base.offset[mask]
        marks = []
        while True:
            tag = int(events[0])
            edge = self.book.edge(tag)
            if edge.boundary is not None:
                return Stroke(Folio(tuple(marks)), edge.boundary, ties)
            marks.append(edge.cell)
            offsets = offsets[events == tag] + 1
            events = base.path[offsets]

    def step(self, logits):
        if self.closed:
            raise ValueError("No decision follows a stop")
        paint = self.propose(logits)
        if self.before_feedback is not None:
            self.before_feedback(len(self.path), paint)
        code = self.book.receive(paint)
        self.path.append(paint)
        self.ids.append(code)
        self.closed = code in self.index.stops
        return code

    def finish(self):
        joined = self.book.render(self.path)
        displayed = Carrier.make(lexicon(), joined)
        try:
            text = self.index.joint.alphabet.spelling.bytes(joined).decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is not None and (
            displayed.unidentified or text != "".join(displayed.characters)
        ):
            raise ArithmeticError("Packet and visible reading disagree")
        return Answer(
            tuple(self.path),
            tuple(self.ids),
            displayed,
            text,
            self.path[-1].boundary if self.closed else "cap",
        )
