"""Let repeated shapes vote for a reading, without touching their original ink.

A page supplies a read-only table. Each further question gets its own temporary
extension of that table. All candidates and all ties have integer costs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from PIL import ImageOps

from . import local_glance as gl
from . import sign_matches as ink
from .stream_camera import Observation, photo

CAP = gl.CAP
MODES = ("local", "shared", "shift")


@dataclass(frozen=True, slots=True)
class Vote:
    index: int
    key: bytes
    at: int
    savings: dict[int, int]

    def __post_init__(self):
        if self.index < 0 or not self.key or self.savings.get(self.at) != CAP:
            raise ValueError("A vote needs a best local reading")
        if any(
            not (0 < p <= CAP and gl.EXT <= j < gl.EXT + gl.N)
            for j, p in self.savings.items()
        ):
            raise ValueError("Invalid local visual price")

    def value(self, common):
        # An exact tie at CAP is kept local.
        return common if common in self.savings else self.at


def vote(index, key, name, gap):
    if gap is None:
        return Vote(index, key, name, {name: CAP})
    delta = gap - gap.min()
    if delta[name - gl.EXT] != 0:
        raise ArithmeticError("Optical minimum changed")
    short = np.flatnonzero(delta < CAP)
    return Vote(index, key, name, {int(i) + gl.EXT: CAP - int(delta[i]) for i in short})


def groups(votes, *, shift=False):
    table = defaultdict(list)
    for j, site in enumerate(votes):
        key = votes[(j + 1) % len(votes)].key if shift else site.key
        table[key].append(site)
    return dict(table)


def optima(votes):
    """Return the *entire* minimizing set. A candidate absent everywhere cannot tie."""
    if not votes:
        raise ValueError("There must be a visible observation")
    score = Counter()
    for site in votes:
        score.update(site.savings)
    high = max(score.values())
    return {k for k, t in score.items() if t == high}


def decide(names, current, prior=None, *, reference=None):
    """Solve all components touching this field. Never change an earlier field."""
    result = names.copy()
    stats = Counter()
    for key, sites in current.items():
        earlier = [] if prior is None else prior.get(key, [])
        total = earlier + sites
        stats["groups"] += 1
        stats["positions"] += len(sites)
        stats["with_prior"] += int(bool(earlier))
        stats["repeated"] += int(len(total) > 1)
        stats["conflict"] += int(len({v.at for v in total}) > 1)
        stats["entries"] += sum(len(v.savings) for v in sites)
        best = optima(total)
        (common,) = best if len(best) == 1 else (None,)
        if reference is not None and reference(total) != best:
            raise ArithmeticError("Dense and sparse candidates disagree")
        stats["tied"] += int(common is None)
        old = stats["edits"]
        for site in sites:
            choice = site.value(common)
            result[site.index] = choice
            stats["edits"] += int(site.at != choice)
        stats["changed_groups"] += int(stats["edits"] > old)
    return result, stats


@dataclass(slots=True)
class Reading:
    observed: Observation
    table: dict
    counts: Counter


class Sheet:
    """Evaluate the usual camera once. Form a small local table for this picture."""

    @torch.inference_mode()
    def __init__(self, sensor, image, *, audit=False):
        tic = perf_counter()
        self.sensor = sensor
        self.paper = photo(image)
        self.field = f = sensor.prepare(self.paper)
        self.local = f.read(sensor.step, "look", check=audit)
        self.base = perf_counter() - tic
        begin = perf_counter()
        gray = self.paper.convert("L")
        votes = []
        self.complete = {} if audit else None
        for i, (at, box) in enumerate(zip(self.local, f.cuts, strict=True)):
            name = int(at)
            if name < gl.EXT or name == sensor.hole:
                continue
            x, y, r, b = box[:4]
            cell = ImageOps.invert(gray.crop((x, y, r, b)))
            key = ink.keys(cell)[ink.ORDER.index("bit16")]
            if key is None:
                continue
            prices = None
            if i in f.faces:
                seat = f.seats[i]
                prices = seat.gap + gl.penalty(f.faces[i], sensor.step)
            z = vote(i, key, name, prices)
            if sensor.hole in z.savings:
                raise ArithmeticError("The open coordinate received a vote")
            votes.append(z)
            if audit:
                if prices is None:
                    row = np.full(gl.N, CAP, dtype=np.int32)
                    row[name - gl.EXT] = 0
                else:
                    row = np.minimum(CAP, prices - prices.min())
                self.complete[id(z)] = row
        self.votes = votes
        self.lookup = perf_counter() - begin

    def render(self, mode, previous=None, *, reference=None):
        if mode not in MODES:
            raise ValueError("Unknown table mode")
        start = perf_counter()
        if mode == "local":
            table = {}
            stats = Counter()
            result = self.local
        else:
            table = groups(self.votes, shift=mode == "shift")
            result, stats = decide(self.local, table, previous, reference=reference)
        stats["decision_s"] += perf_counter() - start
        block = self.field.pack(self.paper, self.sensor.camera, result)
        observation = Observation.from_reading(
            block.reading, register=self.sensor.register
        )
        return Reading(observation, table, stats)
