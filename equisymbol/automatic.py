"""Experimental first-action policy. No prompt parser or membership check precedes the choice."""

from __future__ import annotations

from dataclasses import dataclass

from radial.ilm.library import Visit
from .decide import Choice, Gate
from .desk import Result
from .edition import Consultation
from .pipeline import Pipeline, Response
from .scene import Scene


@dataclass(frozen=True)
class Route:
    """An inspectable decision on a specific scene, before writing any answer."""

    question: Scene
    choice: Choice
    visit: Visit | None

    def __post_init__(self):
        r = self.choice.request
        if (r is None) != (self.visit is None):
            raise ValueError("Inconsistent first action")
        if r is not None:
            if self.visit.reference is not r or self.question.working.visual != r.question:
                raise ValueError("Reference belongs to another question")

    @property
    def status(self):
        if self.visit is None:
            return "direct" if self.choice.score is not None else "overlength"
        return "absent" if self.visit.entry is None else "located"

    def record(self):
        out = self.choice.record()
        out.update(question=self.question.working.visual.fingerprint, status=self.status)
        if self.status == "located":
            e = self.visit.entry
            out.update(entry=e.identity, source=e.page.fingerprint)
        return out


class Automatic:
    """Optional policy on one Pipeline. Its explicit write/read/consult methods remain available.

    Inspect route() before writing, or use answer() for both stages. The latter
    returns the route and ordinary Response, including glyphs and evidence.
    """

    def __init__(self, pipeline: Pipeline, file, sha256):
        if pipeline.pages is None:
            raise ValueError("Supply a collection to the pipeline")
        self.pipeline = pipeline
        self.gate = Gate.load(file, sha256, reader=pipeline._selector.pointer)

    def route(self, *parts) -> Route:
        q = self.pipeline.prepare(*parts)
        choice = self.gate.decide(q.working.visual)
        ref = choice.request
        visit = None if ref is None else Visit(ref, self.pipeline._selector.collection(ref.title))
        return Route(q, choice, visit)

    def write(self, route: Route, *, maximum=128, pictures_only=False) -> Response:
        """Replay the selected page directly, with no second model selection or lookup."""
        if not isinstance(route, Route):
            raise TypeError("Pass the route returned by route()")
        _check(maximum, pictures_only)
        pipe, q, v = self.pipeline, route.question, route.visit
        if v is None or v.entry is None:
            return pipe.write(q, maximum=maximum, pictures_only=pictures_only)
        source = pipe.prepare(v.entry.page)
        model = pipe._illustrated
        gap = model.stream("\n\n").visual
        reply = v.write(model, maximum=maximum, project=not pictures_only)
        result = Result(Consultation(v, q), reply, model, pictures_only)
        return Response(q, source, reply, result, gap)

    def answer(self, *parts, maximum=128, pictures_only=False) -> tuple[Route, Response]:
        _check(maximum, pictures_only)
        route = self.route(*parts)
        return route, self.write(route, maximum=maximum, pictures_only=pictures_only)


def _check(maximum, pictures_only):
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 128:
        raise ValueError("Choose one to 128 decisions")
    if not isinstance(pictures_only, bool):
        raise TypeError("pictures_only must be a boolean")
