"""An editable visual stream with an immutable view of its sources."""

from __future__ import annotations
from dataclasses import dataclass
from radial.ilm.language import Copy, Glyph, Tape
from radial.ilm.quotation import quote
from .lines import Reading, Decision


@dataclass(frozen=True)
class Edit:
    before: str
    after: str
    measured: Decision | None


class _Kept:
    @staticmethod
    def accepts(h):
        return isinstance(h, Decision) and h.slot is not None


@dataclass(frozen=True)
class Scene:
    """The same ordinal denotes the same physical observation in both views.

    The input layer can combine typed, tokenized and photographic pieces.
    Edits are explicit, single-cell substitutions on the working view. Use
    the original view to cite ink even after the proposed spelling changes.
    """

    original: Tape
    working: Tape
    hits: tuple[Decision | Edit | None, ...]

    def __post_init__(self):
        if not len(self.original) == len(self.working) == len(self.hits):
            raise ValueError("Keep one working position per original position")
        if any(v is not None for v in self.working.doc.readings):
            raise ValueError("The working stream must be anonymous")

    @property
    def alignment(self):
        return self

    @property
    def gate(self):
        return _Kept

    def __len__(self):
        return len(self.hits)

    def quote(self, start, stop):
        return quote(self.original, start, stop)

    def restore(self, selection):
        """Resolve a protected pointer against the current view, then return its original ink."""
        copy = selection if isinstance(selection, Copy) else getattr(selection, "copy", None)
        if not isinstance(copy, Copy):
            raise ValueError("Expected a protected copy or a reply with a source address")
        checked = copy.apply(self.working)
        start = checked.origin[0]["position"]
        return self.quote(start, start + len(checked.visual))

    def replace(self, position, glyph: Glyph):
        working = self.working.replace(position, glyph)
        prev = self.hits[position]
        base = prev.measured if isinstance(prev, Edit) else prev
        edited = Edit(self.working.cells[position].digest, working.cells[position].digest, base)
        return Scene(
            self.original, working, self.hits[:position] + (edited,) + self.hits[position + 1 :]
        )

    def observe_again(self, position):
        """Put one raw picture back into the model-facing stream."""
        if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(self):
            raise ValueError("Invalid position")
        return self.replace(position, self.original.cells[position])

    def consult(self, edition):
        from .edition import Consultation

        return Consultation(edition.reader.visit(self.working), self)

    def ask(self, desk, *, maximum=128, locate_only=False, pictures_only=False):
        """Pointer, lookup and optional visual writing. Preserve all measured positions."""
        from .desk import Result

        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 128:
            raise ValueError("Choose one to 128 decisions")
        if not isinstance(pictures_only, bool) or not isinstance(locate_only, bool):
            raise TypeError("Use boolean output flags")
        query = self.consult(desk)
        answer = None
        if desk.writable and not locate_only and query.visit.entry is not None:
            answer = desk.write(query, maximum=maximum, project=not pictures_only)
        return Result(query, answer, desk.model, pictures_only)


def combine(layer, parts):
    """Measure each input at most once, even when asking about it repeatedly."""
    if not 1 <= len(parts) <= 256:
        raise ValueError("Use 1 to 256 parts")
    original = []
    proposed = []
    choices = []
    for part in parts:
        view = layer.separate(part)
        if isinstance(view, (Reading, Scene)):
            original.append(view.original)
            proposed.append(view.working)
            choices.extend(view.hits)
        else:
            tape = layer.stream(view)
            original.append(tape)
            proposed.append(tape)
            choices.extend([None] * len(tape))
    return Scene(layer.stream(*original), layer.stream(*proposed).blind(), tuple(choices))
