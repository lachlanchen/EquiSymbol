"""Aligned views of a question and its visual source. Group endpoints are half-open.

The grouping may map one source mark to several and vice versa. The learning
interface deliberately knows neither the spelling of a group nor its class.
"""

from __future__ import annotations

from dataclasses import dataclass

from .language import Input
from .records import Media
from ..stream_folio import Folio, Glyph


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def spans(items, n):
    if items is None:
        return ()
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("Omit spans entirely for an unlabelled view")
    result = []
    for t in items:
        if (
            not isinstance(t, (list, tuple))
            or len(t) != 2
            or not all(integer(i) for i in t)
            or not 0 <= t[0] < t[1] <= n
            or t[1] - t[0] > 96
        ):
            raise ValueError("An answer needs [start, stop] inside the source, up to 96 cells")
        result.append(tuple(t))
    if len(set(result)) != len(result):
        raise ValueError("Duplicate target intervals overstate their mass")
    return tuple(result)


@dataclass(frozen=True)
class View:
    question: Folio
    source: Folio
    answers: tuple[tuple[int, int], ...] = ()
    blank: bool = False

    def __post_init__(self):
        for page in (self.question, self.source):
            if not isinstance(page, Folio) or not len(page) or page.strip_labels() != page:
                raise ValueError("Supply only nonempty anonymous pictures")
        if len(self.question) + len(self.source) > 960:
            raise ValueError("Split the example at a question plus source length of 960")
        if self.answers and self.answers != spans(self.answers, len(self.source)):
            raise ValueError("Expected immutable source intervals")
        if (
            not isinstance(self.answers, tuple)
            or not isinstance(self.blank, bool)
            or self.blank
            and self.answers
        ):
            raise ValueError("Unprompted pages are prediction-only")

    @classmethod
    def read(cls, media, spec, *, default=None):
        if (
            not isinstance(spec, dict)
            or "source" not in spec
            or set(spec) - {"question", "source", "spans"}
        ):
            raise ValueError("A visual view takes question, source and optional answer spans")
        if "question" in spec:
            q, blank = media.field(spec["question"]).visual, False
        elif default is not None:
            q, blank = default.question, default.blank
        else:
            q, blank = Folio((Glyph(1, 1, b"\xff" * 4),)), True
        page = media.field(spec["source"]).visual
        return cls(q, page, spans(spec.get("spans"), len(page)), blank)


def correspondence(a, b, ends=None):
    """(i,j) closes a matched group at source offsets i and j. No padding or phantom marks."""
    if ends is None:
        if a != b:
            raise ValueError("Unequal print lengths need explicit group ends")
        return tuple((i, i) for i in range(1, a + 1))
    if not isinstance(ends, (list, tuple)) or not ends or len(ends) > min(a, b):
        raise ValueError("Use one pair of exclusive ends per group")
    out = []
    u = v = 0
    for x in ends:
        if (
            not isinstance(x, (list, tuple))
            or len(x) != 2
            or not all(integer(i) for i in x)
            or not (u < x[0] <= a and v < x[1] <= b)
        ):
            raise ValueError("Group endpoints must increase on both pages")
        u, v = x
        out.append((u, v))
    if (u, v) != (a, b):
        raise ValueError("Omitted a group at the end of the page")
    return tuple(out)


@dataclass(frozen=True)
class Pair:
    id: str
    first: View
    other: View | None = None
    ends: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or not 1 <= len(self.id) <= 256:
            raise ValueError("Use a short nonempty example identifier")
        if self.other is None and self.ends is not None:
            raise ValueError("Only parallel views need endpoints")
        v = self.other or self.first
        if self.first.blank != v.blank:
            raise ValueError("Cannot pair a question with unprompted ink")
        checked = correspondence(len(self.first.source), len(v.source), self.ends)
        if self.ends is not None and checked != self.ends:
            raise ValueError("Use immutable grouped addresses")

    @property
    def links(self):
        return correspondence(len(self.first.source), len((self.other or self.first).source), self.ends)

    @classmethod
    def read(cls, spec, *, layer=None, root=None):
        if not isinstance(spec, dict) or "id" not in spec:
            raise ValueError("An input record needs an id")
        data = dict(spec)
        key = data.pop("id")
        parallel = data.pop("other", None)
        ends = data.pop("ends", None)
        media = Media(layer or Input(), root=root)
        a = View.read(media, data)
        b = None if parallel is None else View.read(media, parallel, default=a)
        groups = correspondence(len(a.source), len((b or a).source), ends) if ends is not None else None
        return cls(key, a, b, groups)
