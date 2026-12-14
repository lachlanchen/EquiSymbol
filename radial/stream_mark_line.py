"""Closed line proposals with reversible frames. Single marks keep the first decision."""

from __future__ import annotations
from dataclasses import dataclass
from .stream_folio import size_ok
from .stream_ink_crossings import crossings
from .stream_run_camera import Reader, RunInput, Plan, plane

METHODS = ("corrected", "checked", "strict")


def valid(box):
    a, b, c, d = box
    return size_ok(c - a + 9, d - b + 9)


def inspect(image, proposal, limit):
    """Measure only the ink retained by each actual returned cell."""
    if not proposal.count:
        return ()
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError("Invalid limit")
    sites = proposal.boxes(image.size)
    levels = []
    for box in sites:
        if not valid(box):
            levels.append(None)
            continue
        g = plane(image.crop(box))
        levels.append(crossings(g) if g.max() > g.min() else None)
    return tuple(levels)


def admissible(values, limit):
    return bool(values) and all(k is not None and k <= limit for k in values)


def singletons(image, proposal, sensor):
    return bool(proposal.count) and all(
        sensor.probability(image.crop(box)) > sensor.threshold for box in proposal.boxes(image.size)
    )


@dataclass(frozen=True)
class Nested:
    reader: Reader
    sensor: object
    limit: int
    method: str = "checked"

    def __post_init__(self):
        if (
            self.method not in METHODS
            or not isinstance(self.limit, int)
            or isinstance(self.limit, bool)
            or self.limit < 0
        ):
            raise ValueError("Unsupported inspection rule")

    @property
    def threshold(self):
        return self.reader.threshold

    @property
    def digest(self):
        return self.reader.digest

    def plan(self, image):
        p = self.reader.plan(image)
        if not p.count:
            return p
        allow = all(map(valid, p.boxes(image.size)))
        if allow and self.method != "corrected":
            allow = admissible(inspect(image, p, self.limit), self.limit)
        if allow and self.method == "strict":
            allow = singletons(image, p, self.sensor)
        return p if allow else Plan(-1, 0, p.confidence, ())


def mount(camera, reader, method="checked"):
    """No question text, script label or direction is required."""
    return RunInput(camera, Nested(reader, camera.sensor, camera.limit, method))
