"""Represent covered positions on documents of up to 262,144 measured glyphs.

A prediction is a signed vector in the reader's feature space. The carrier
retains the original marks. Neither the vector nor its norm is a transcription.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from bisect import bisect_left
import json
from pathlib import Path

from .language import Model
from .paper import BookInput
from ..stream_folio import Folio
from ..stream_scroll import windows

ROOT = Path(__file__).resolve().parents[2] / "models" / "glyph-stream" / "prediction"


def sources(name, folder=ROOT):
    if name not in ("effect", "detached"):
        raise ValueError("Use effect or detached, or provide a custom checkpoint")
    folder = Path(folder)
    meta = json.loads((folder / "models.json").read_bytes())
    key = meta["models"][name]
    return folder / (name + ".safetensors"), key["weights"]


def schedule(question, source, indices):
    """Every window sees all its own holes. Preserve the caller's order on output."""
    from .context import cover

    order = cover(source, indices)
    sorted_sites = sorted(order)
    grouped = []
    for a, b in windows(question, source):
        lo = bisect_left(sorted_sites, a)
        hi = bisect_left(sorted_sites, b)
        if hi != lo:
            grouped.append((a, b, tuple(v - a for v in sorted_sites[lo:hi])))
    return order, tuple(grouped)


@dataclass(frozen=True)
class Inspection:
    prediction: object
    erased: object
    coverage: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]
    reference: object | None = None

    def __post_init__(self):
        if (
            self.prediction.positions != self.erased.positions
            or len(self.coverage) != len(self.prediction.positions)
            or min(self.coverage) <= 0
        ):
            raise ValueError("Incomplete predictions")
        if self.reference is not None and self.reference.positions != self.prediction.positions:
            raise ValueError("Unexpected diagnostic positions")

    @property
    def difference(self):
        return self.prediction.values - self.erased.values

    def comparison(self):
        if self.reference is None:
            raise ValueError("No full-page diagnostic was requested")
        return self.prediction.compare(self.reference)


class PredictiveReader:
    """Share an input layer across blind prediction, visible-page diagnostics and quotation.

    Passing a path and external digest supports a new model trained with
    radial.ilm.train. The local release includes only the first prespecified
    pair of terminal readers, and no target encoder, optimizer or answer table.
    """

    def __init__(self, path, pin, *, layer=None, device="cpu", mode="effect"):
        self.path = Path(path)
        self.pin = pin
        self.input = BookInput(press="trained") if layer is None else layer
        self.device = device
        self.mode = mode

    @classmethod
    def bundled(cls, name="effect", **opts):
        return cls(*sources(name), mode=name, **opts)

    @cached_property
    def context(self):
        from .context import Context

        return Context.load(self.path, self.pin, mode=self.mode, layer=self.input, device=self.device)

    @cached_property
    def reader(self):
        return Model.load(self.path, self.pin, layer=self.input)

    def stream(self, *parts):
        return self.input.stream(*parts)

    def read(self, question, source, **opts):
        """One visible-page quotation using the student. Does not call the predictor."""
        return self.reader.read(question, source, **opts)

    def inspect(self, question, source, sites, *, reveal=False):
        """Predict independently in every covering window, then take the arithmetic mean.

        Compute both masked fields completely before the optional full-page pass.
        Reveal evaluates against the exported student in its own coordinates.
        The training-only moving teacher is absent.
        """
        import torch
        from .context import Field

        q = self.stream(question)
        p = self.stream(source)
        order, plan = schedule(len(q), len(p), sites)
        land = {v: i for i, v in enumerate(order)}
        visits = defaultdict(int)
        a, b, ref = ({} for _ in range(3))

        def append(store, vectors, absolute):
            for i, j in enumerate(absolute):
                if j in store:
                    store[j] = store[j] + vectors[i]
                else:
                    store[j] = vectors[i].clone()

        def finish(store):
            return Field(order, torch.stack([store[i] / visits[i] for i in order]))

        for left, right, hidden in plan:
            view = Folio(p.cells[left:right])
            addresses = [left + k for k in hidden]
            for k in addresses:
                visits[k] += 1
            append(a, self.context.predict(q, view, hidden).values, addresses)
            append(b, self.context.predict(q, view, hidden, erased=True).values, addresses)
        if set(visits) != set(land):
            raise ArithmeticError("Requested address omitted")
        prediction, erased = finish(a), finish(b)
        if reveal:
            for left, right, hidden in plan:
                view = Folio(p.cells[left:right])
                diagnostic = self.context.encode(q, view, kind="effect").values
                append(ref, diagnostic[list(hidden)], [left + k for k in hidden])
        return Inspection(
            prediction,
            erased,
            tuple(visits[j] for j in order),
            tuple((start, end) for start, end, _ in plan),
            finish(ref) if reveal else None,
        )
