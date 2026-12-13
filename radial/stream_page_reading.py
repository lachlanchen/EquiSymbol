"""Read through a reversible sequence of original rectangles.

One spelling or an image-only slot per cell. Only synthetic line separators
can disappear from the language view, and each omission has an address.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import stream_flow as layout
from .stream_folio import Folio
from .stream_exchange import dumps, loads


PIN = "6a60b2baaec9590f1902eb69e0d8a102b7998871f14d65fbb37e37b392ff18ce"


@dataclass(frozen=True)
class Reading:
    page: Folio
    candidate: tuple[str | None, ...]
    plan: layout.Plan
    letters: tuple[str | None, ...]
    mapping: layout.Surface
    method: str

    def __post_init__(self):
        if len(self.page) != len(self.candidate) or len(self.plan.source) != len(self.page):
            raise ValueError("Check the input address space")
        if tuple(sorted(self.mapping.positions + self.mapping.excluded)) != tuple(range(len(self.page))):
            raise ValueError("Missing original position")
        if tuple(sorted(self.mapping.positions)) != self.mapping.positions or len(
            self.mapping.positions
        ) != len(self.letters):
            raise ValueError("Nonmonotone reading")
        changed = {
            i
            for i, (orig, new) in enumerate(zip(self.candidate, self.original_order(), strict=True))
            if orig != new
        }
        replace = {b.at for b in self.plan.breaks}
        for i in changed.union(self.mapping.excluded):
            g = self.page.cells[i]
            if (
                i not in replace
                or g.method != "layout"
                or g.box is not None
                or self.plan.source[i] != "\n"
            ):
                raise ValueError("Cannot remove or reflow a source image")
        assert self.mapping.value == "".join(layout.UNKNOWN if c is None else c for c in self.letters)

    def original_order(self):
        result = list(self.candidate)
        for i, c in zip(self.mapping.positions, self.letters, strict=True):
            result[i] = c
        return tuple(result)

    def surface(self, joint):
        spelling = joint.alphabet.spelling
        wrapped = []
        for i, v in zip(self.mapping.positions, self.letters, strict=True):
            if v is None:
                wrapped.append(self.page.cells[i].anonymous())
            else:
                g = spelling.cell(v)
                if joint.known(g) != v:
                    raise ArithmeticError("Cannot encode a proposed character without damage")
                wrapped.append(g)
        glyphs = Folio(tuple(wrapped))
        x = joint.read(loads(dumps(joint.encode(glyphs)), joint)).cells
        if x.strip_labels() != glyphs.strip_labels():
            raise ArithmeticError("Changed language view")
        return x

    def quote(self, start, end):
        lft, rgt = self.mapping.interval(start, end)
        return Folio(self.page.cells[lft:rgt])

    def record(self):
        return dict(
            method=self.method,
            characters=list(self.letters),
            text=self.mapping.value,
            latent=self.plan.source,
            signals=[asdict(item) for item in self.plan.breaks],
            positions=list(self.mapping.positions),
            omitted=list(self.mapping.excluded),
            image_only=[
                k for k, i in zip(self.mapping.positions, self.letters, strict=True) if i is None
            ],
            original=self.page.fingerprint,
        )


def resolve(model, page, method, *, confidence=0.0, replace: dict[int, str | None] | None = None):
    if not isinstance(page, Folio) or not len(page):
        raise ValueError("Provide at least one camera slot")
    if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
        raise ValueError("A finite confidence threshold between zero and one is required")
    activation = replace or {}
    if any(isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < len(page) for k in activation):
        raise ValueError("No visual slot at the requested position")
    fields = []
    observed = []
    candidate = []
    for i, g in enumerate(page.cells):
        if g.method == "layout" and g.box is None:
            ch = g.text
            if i in activation:
                raise ValueError("A layout separator is not an observed rectangle")
            proposed = ch
        elif g.method in ("ink", "midpoint") and g.box is not None:
            ch = g.suggested
            proposed = ch if g.confidence is not None and g.confidence >= confidence else None
        else:
            ch = proposed = None
        if i in activation:
            ch = proposed = activation[i]
        if ch is not None and (not isinstance(ch, str) or len(ch) != 1 or 0xD800 <= ord(ch) <= 0xDFFF):
            raise ValueError("One provisional scalar per address")
        observed.append(ch if ch is not None else layout.UNKNOWN)
        candidate.append(proposed)
        fields.append((g.box, g.method, g.line))
    plan = layout.read(model, "".join(observed), fields)
    raw = "".join(c if c is not None else layout.UNKNOWN for c in candidate)
    ready = plan.apply(method, values=raw)
    output = tuple(
        c if candidate[k] is not None else None
        for k, c in zip(ready.positions, ready.value, strict=True)
    )
    return Reading(page, tuple(candidate), plan, output, ready, method)
