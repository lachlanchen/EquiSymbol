"""Carry one editable visual stream through interpretation, writing and quotation.

Input and output transcriptions are optional. The trainable models make their
decisions on the working cells. The returned citations also retain the camera's
measurements, before an optical match or an explicit edit changed their ink.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from functools import cached_property

from radial.ilm.language import Folio, Glyph, Lens, Reply
from radial.ilm.tokens import lexicon
from radial.ilm.workbench import ILM
from .desk import CORRECTION, Result, index
from .edition import Consultation, attach
from .library import HERE, library
from .scene import Scene
from .vision import VisualInput

RESIDUAL = (
    HERE / "residual.safetensors",
    "4b2c070d0d0733d73c2418f5bc3f19832f9c1a3ca524411ffabb121f13fc50f8",
)
LAYERS = {"full": CORRECTION, "small": RESIDUAL}


@dataclass(frozen=True)
class Citation:
    """One displayed output site and its source. A drawing has no source address."""

    action: str
    field: str | None
    position: int | None
    emitted: Glyph
    observed: Glyph

    @property
    def changed(self):
        return self.emitted != self.observed

    def record(self):
        return dict(
            action=self.action,
            field=self.field,
            position=self.position,
            emitted=self.emitted.digest,
            observed=self.observed.digest,
        )


def _index(value, n):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < n:
        raise ValueError("A citation lies outside its visual field")
    return value


@dataclass(frozen=True)
class Response:
    """The committed reply, aligned with its original input marks.

    An optional dictionary visit is returned even if it found no page. A
    working glyph can differ from its cited observation. The model has not
    written the alternative evidence view.
    """

    question: Scene
    source: Scene | None
    reply: Reply | None
    visit: Result | None = None
    _separator: Folio | None = field(default=None, repr=False)
    citations: tuple[Citation, ...] = field(init=False)

    def __post_init__(self):
        if self.visit is not None:
            if self.visit.answer is not self.reply or self.visit.query.exposure is not self.question:
                raise ValueError("Mismatched visit and response")
            if (self.source is None) != (self.visit.page is None) or (
                self.source is not None and self.source.working.visual != self.visit.page
            ):
                raise ValueError("Wrong page for this visit")
        if self.reply is None and self.visit is None:
            raise ValueError("A response needs a reply or a visit")
        object.__setattr__(self, "citations", tuple(self._resolve()))

    def _origin(self, name, pos):
        # Only dictionary writing concatenates its page, gap and question.
        if self.visit is not None:
            if self.source is None or name != "question" or not self._separator:
                raise ValueError("A dictionary lift needs the original prompt")
            n, g = len(self.source), len(self._separator)
            _index(pos, n + g + len(self.question))
            if pos < n:
                name = "source"
            elif pos < n + g:
                v = self._separator.cells[pos - n]
                return "separator", pos - n, v, v
            else:
                pos -= n + g
        if name == "question":
            scene = self.question
        elif name == "source" and self.source is not None:
            scene = self.source
        else:
            raise ValueError("Unknown citation field")
        _index(pos, len(scene))
        return name, pos, scene.working.cells[pos], scene.original.cells[pos]

    def _resolve(self):
        a = self.reply
        if a is None:
            return
        quoting = a.copy is not None
        if quoting:
            if self.source is None or self.visit is not None:
                raise ValueError("A quotation needs its source")
            checked = a.copy.apply(self.source.working)
            if checked.visual != a.visual or checked.origin != a.origin:
                raise ValueError("Quoted cells or protected address changed")
        for mark, origin in zip(a.visual.cells, a.origin, strict=True):
            if not quoting and origin.get("action") == "draw":
                if "position" in origin or "field" in origin:
                    raise ValueError("A drawing cannot claim a source address")
                yield Citation("draw", None, None, mark, mark)
                continue
            if not quoting and origin.get("action") != "lift":
                raise ValueError("Expected a source lift or a drawing")
            name, pos, working, observed = self._origin(
                "source" if quoting else origin.get("field"), origin.get("position")
            )
            if mark != working:
                raise ValueError("Cited glyph differs from the working input")
            yield Citation("quote" if quoting else "lift", name, pos, mark, observed)

    @property
    def visual(self):
        return None if self.reply is None else self.reply.visual

    @property
    def evidence(self):
        """Keep drawings and show each cited picture before matching or editing."""
        if self.reply is None:
            return None
        return Folio(tuple(c.observed for c in self.citations))

    @property
    def status(self):
        if self.visit is not None:
            return self.visit.status
        return "quoted" if self.reply.copy is not None else "generated"

    def locate(self, i):
        """Return the original cell address, including its camera box if measured."""
        c = self.citations[_index(i, len(self.citations))]
        if c.field not in ("question", "source"):
            return None
        scene = self.question if c.field == "question" else self.source
        return dict(field=c.field, **scene.quote(c.position, c.position + 1).origin[0])

    def spelling(self):
        """Post hoc exact label or an unassigned cell. No optical guessing here."""
        if self.reply is None:
            raise LookupError("This request has no emitted reply")
        names = lexicon()
        return Lens(
            tuple(
                label if label is not None else names.known(c)
                for label, c in zip(self.reply.projection.cells, self.visual.cells, strict=True)
            )
        )


class Pipeline:
    """An explicit choice of reader, representation predictor, writer or collection.

    The bundled reader and pen can be used on their own. Supply writer= to
    load the measured print-feedback model. Only illustrated requests use
    the optional emission correction. Model instances are lazy. Pass Scene
    objects between calls to retain the geometry without detecting it again.
    """

    def __init__(self, *, layer=None, writer=None, pages=None, correction="full", device="cpu"):
        if correction is not None and correction not in LAYERS:
            raise ValueError("Select full, small, or no illustrated correction")
        self.layer = VisualInput(device=device) if layer is None else layer
        self.writer = writer
        self.pages = pages
        self.correction = correction
        self.device = device

    def prepare(self, *parts):
        """Join typed strings, token pieces, raw images, glyphs or earlier scenes."""
        if len(parts) == 1 and isinstance(parts[0], Scene):
            return parts[0]
        return self.layer.prepare(*parts)

    @cached_property
    def model(self):
        if self.writer is None:
            return ILM(layer=self.layer, device=self.device)
        from .feedback import feedback

        return feedback(self.writer, layer=self.layer, device=self.device)

    @cached_property
    def _selector(self):
        if self.pages is None:
            raise ValueError("Supply pages for collection lookup")
        return library(index(self.pages, self.layer), model=self.model, device=self.device)

    @cached_property
    def _illustrated(self):
        if self.writer is None or self.correction is None:
            return self.model
        model = copy(self.model)
        model.pen = attach(self.model.pen, *LAYERS[self.correction])
        return model

    def read(self, question, source, *, mode="aligned"):
        """Select a source span. The protected reply and camera strip are both available."""
        q, p = self.prepare(question), self.prepare(source)
        return Response(q, p, self.model.read(q.working, p.working, mode=mode))

    def inspect(self, question, source, sites, *, reveal=False):
        """Expose the actual latent predictions with the specified source sites covered."""
        q, p = self.prepare(question), self.prepare(source)
        return self.model.inspect(q.working, p.working, sites, reveal=reveal)

    def write(self, question, source=None, *, maximum=128, pictures_only=False, **options):
        """No lookup, automatic intent routing or example substitution."""
        if not isinstance(pictures_only, bool):
            raise TypeError("pictures_only must be a boolean")
        q = self.prepare(question)
        p = None if source is None else self.prepare(source)
        reply = self.model.write(
            q.working,
            None if p is None else p.working,
            maximum=maximum,
            project=not pictures_only,
            **options,
        )
        return Response(q, p, reply)

    def consult(self, question, *, maximum=128, pictures_only=False, locate_only=False):
        """One subject selection and at most one lookup. Missing documents stay missing."""
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 128:
            raise ValueError("Choose one to 128 decisions")
        if not isinstance(pictures_only, bool) or not isinstance(locate_only, bool):
            raise TypeError("Expected boolean switches")
        q = self.prepare(question)
        visit = self._selector.visit(q.working)
        source = None if visit.entry is None else self.prepare(visit.entry.page)
        model = self.model
        reply = gap = None
        if source is not None and self.writer is not None and not locate_only:
            model = self._illustrated
            gap = model.stream("\n\n").visual
            reply = visit.write(model, maximum=maximum, project=not pictures_only)
        result = Result(Consultation(visit, q), reply, model, pictures_only)
        return Response(q, source, reply, result, gap)
