"""Matched visual lessons. Preserve a site's meaning when its pixels change.

There are two questions and two original answer spans, each given as [start, stop).
New images replace whole spans, including all of the original answer glyphs.
Learners receive anonymous images. Addresses are targets only.
"""

from __future__ import annotations
from dataclasses import dataclass
from .views import spans, Pair, View
from ..stream_folio import Folio, Glyph


def render(page, target, other, codes):
    """Transport two answers through simultaneous edits, preserving their question order."""
    locs = list(target) + list(other)
    if (
        len(target) != 2
        or len(locs) not in (2, 4)
        or len(codes) != len(locs)
        or len(set(codes)) != len(codes)
        or set(page).intersection(codes)
    ):
        raise ValueError("Need two sites, optionally two distractors, and fresh marks")
    one = []
    two = []
    pos = [None, None]
    last = 0
    for (i, n), k in sorted((a, k) for k, a in enumerate(locs)):
        if i < last or n < 1 or i + n > len(page):
            raise ValueError("Invalid source interval")
        one.extend(page[last:i])
        two.extend(page[last:i])
        if k < 2:
            pos[k] = (len(one), 1)
        one.append(codes[k])
        two.append(codes[(k + len(codes) // 2) % len(codes)])
        last = i + n
    one.extend(page[last:])
    two.extend(page[last:])
    return one, two, *pos


@dataclass(frozen=True)
class Challenge:
    """Answer sites are in question order, even if the text answers them in reverse."""

    pairs: tuple[Pair, Pair]

    def evaluate(self, model):
        """Ask both questions in both layouts. Check position, ink and terminal edge."""
        trials = []
        for role in ("first", "other"):
            for pair in self.pairs:
                view = getattr(pair, role)
                answer = model.read(view.question, view.source)
                a, b = view.answers[0]
                expected = view.source.cells[a:b]
                exact = (
                    answer.stop == "edge"
                    and tuple(o["position"] for o in answer.origin) == tuple(range(a, b))
                    and answer.visual.cells == expected
                )
                trials.append((answer, exact))
        return tuple(trials)


def challenge(model, source, questions, answers, marks, *, distractors=(), name="swap"):
    """Create two training pairs, or call .evaluate(model) on the result.

    Input and question fields accept normal ILM streams. Pass two fresh Glyph
    objects for an exchange or four for competing pictures. In the latter
    case give two further half-open intervals in original coordinates. Each
    mark in the first assignment is moved to a different role in the second.
    """

    def bits(value):
        return model.stream(value).visual.strip_labels()

    page = bits(source)
    q = tuple(map(bits, questions))
    if len(q) != 2 or q[0] == q[1] or not isinstance(name, str) or not name:
        raise ValueError("Give two distinct questions and a lesson name")

    def places(v):
        cuts = spans(tuple(v), len(page))
        return [(a, b - a) for a, b in cuts]

    pictures = tuple(marks)
    if not all(isinstance(m, Glyph) for m in pictures):
        raise TypeError("Supply the drawings as Glyph objects")
    fresh = [m.anonymous() for m in pictures]
    if any(m in q[0].cells or m in q[1].cells for m in fresh):
        raise ValueError("Questions must not contain the marks")
    if distractors is None:
        raise ValueError("Use an empty sequence for a two-mark exchange")
    extra = tuple(distractors)
    a, b, x, y = render(list(page.cells), places(answers), places(extra) if extra else [], fresh)
    layouts = (Folio(tuple(a)), Folio(tuple(b)))

    def lesson(k, site):
        i, n = site
        return Pair(f"{name}/{k}", *(View(q[k], p, ((i, i + n),)) for p in layouts))

    return Challenge((lesson(0, x), lesson(1, y)))
