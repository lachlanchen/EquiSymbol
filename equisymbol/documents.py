"""Query, predict and quote from one immutable visual document.

The masked path receives no cached features. The visible field is useful as
a training target, but must never be passed to a learner as blinded input.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from numbers import Integral
import json

import numpy as np

from radial.ilm.workbench import ILM
from radial.ilm.language import Tape
from radial.ilm.weights import read_file, split
from radial.ilm.forecast import PredictiveReader, sources
from radial.ilm.neighbourhood import Ranker, RegionPage, features, columns
from radial.ilm.evidence import regions
from radial.ilm.overlap import key
from radial.ilm.shared import Page, Reader
from radial.ilm.quotation import Quotation, quote
from radial.stream_folio import LIMIT

LOCATION = Path(__file__).resolve().parent
ROOT = LOCATION if (LOCATION / "radial").is_dir() else LOCATION.parent
BUNDLE = ROOT / "models/glyph-stream/lines/ranker.json"
PIN = "2ae9fa88228904bee0bce4aa148da15613c0b5935ae06f966b4c2ef16cb3f6be"

__all__ = [
    "Document",
    "Ranker",
    "quote",
    "Quotation",
    "region_ranker",
    "shared_reader",
    "fit_regions",
    "export_ranker",
]


def region_ranker(mode="ordered"):
    """Choose a pretrained region ranker. Each call verifies the artifact."""
    return Ranker.load(BUNDLE, PIN, mode=mode)


def shared_reader(name="effect", *, checkpoint=None, device="cpu", **options):
    """Create one ILM whose page encoder, reader and predictor share trained weights.

    Pass checkpoint=(path, sha256) to load an export with a prediction head.
    In that case name identifies the training objective. The ordinary span
    and visible-field paths are CPU only. The optional Torch path uses device.
    """
    if name not in ("effect", "detached"):
        raise ValueError("Use effect or detached")
    if set(options).intersection({"predictor", "reader", "edition"}):
        raise TypeError("Use ILM directly for separate models")
    path, pin = sources(name) if checkpoint is None else checkpoint
    weights, head = split(read_file(Path(path), pin))
    if not head:
        raise ValueError("A shared reader requires a prediction head")
    net = Reader(weights)
    model = ILM(reader=net, edition=pin, device=device, **options)
    model._predictor = PredictiveReader(Path(path), pin, layer=model.input, device=device, mode=name)
    return model


@dataclass(frozen=True, init=False, eq=False)
class Document:
    """A visual page. Use model=shared_reader() to share a model across pages.

    A different ILM may be used as well. Its read method stays in control.
    Call regions(bounds) for a separate, explicitly chosen region scorer.
    """

    model: ILM
    tape: Tape

    def __init__(self, *parts, model=None):
        net = shared_reader() if model is None else model
        if not isinstance(net, ILM):
            raise TypeError("Expected an ILM instance")
        object.__setattr__(self, "model", net)
        object.__setattr__(self, "tape", net.stream(*parts))

    @cached_property
    def _page(self):
        if isinstance(self.model.reader, Reader):
            return Page(self.model, self.tape)
        return self.model.page(self.tape)

    def read(self, question, *, mode="aligned"):
        return self._page.read(question, mode=mode)

    def inspect(self, question, sites, *, reveal=False):
        # Do not look up _page, even if the caller has read the page before.
        return self.model.inspect(question, self.tape, sites, reveal=reveal)

    def fields(self, questions):
        """Return visible and erased fields, never a masked prediction."""
        if not isinstance(self._page, Page):
            raise ValueError("Obtaining complete fields requires shared_reader()")
        return self._page.fields(questions)

    def write(self, question, **options):
        """Run the separately trained visual writer, not an extractive read."""
        return self.model.write(question, self.tape, **options)

    def quote(self, start, stop):
        """Return the original [start,stop) cells, even for unnamed marks."""
        return quote(self.tape, start, stop)

    def replace(self, index, mark):
        """Return a new document. No hidden cache survives a change of ink."""
        return Document(self.tape.replace(index, mark), model=self.model)

    def regions(self, bounds, *, ranker="ordered"):
        """Return a reusable page scorer with explicit half-open candidate regions."""
        if isinstance(ranker, str):
            ranker = region_ranker(ranker)
        if not isinstance(ranker, Ranker):
            raise TypeError("Expected Ranker weights or a bundled mode")
        return RegionPage(self.model, self.tape, bounds, ranker)


def fit_regions(course, *, mode="ordered", ridge=0.001, max_iter=256):
    """Fit a fresh listwise head on (document, query, bounds, correct_index).

    Each row uses one document and at least two candidates, with a zero-based
    winning index in the caller's order. Only ink, layout and indices enter
    the fit. SciPy is required only here. No case data go into the export.
    """
    from radial.ilm.coverage_fit import Loss

    rows = []
    labels = []
    sizes = []
    for doc, question, bounds, winner in course:
        if not isinstance(doc, Document):
            raise TypeError("Each row must carry a Document")
        boxes = regions(bounds, len(doc.tape))
        if len(boxes) < 2 or sum(x.length for x in boxes) > LIMIT:
            raise ValueError("Use two or more regions within a folio")
        if isinstance(winner, bool) or not isinstance(winner, Integral) or not 0 <= winner < len(boxes):
            raise ValueError("Invalid region index")
        q = doc.model.stream(question)
        obs = features(
            tuple(key(x) for x in q.cells),
            tuple(tuple(key(x) for x in doc.tape.cells[b.start : b.stop]) for b in boxes),
        )
        rows.append(obs)
        sizes.append(len(boxes))
        labels.append(int(winner))
    if not rows:
        raise ValueError("Empty course")
    return Loss(np.concatenate(rows), sizes, labels, mode=mode, ridge=ridge).fit(max_iter=max_iter)


def export_ranker(ranker, path):
    """Write just one fitted region head, refuse overwrites and return its SHA-256."""
    if not isinstance(ranker, Ranker):
        raise TypeError("Expected Ranker")
    row = dict(columns=columns(ranker.mode), coefficient=[float(x) for x in ranker.coefficient])
    data = dict(schema="ilm.region.equality.1", models={ranker.mode: row})
    buf = json.dumps(
        data, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode()
    with Path(path).open("xb") as f:
        f.write(buf)
    return sha256(buf).hexdigest()
