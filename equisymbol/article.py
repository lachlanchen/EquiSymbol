"""Local article search. All matching starts from photographed or supplied glyphs.

The index sees one ordered sequence of anonymous cells per region. A region
may also be a typed string or a complete EquiSymbol packet. The caller
provides the field boundary, never a supporting-passage label.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
from radial.stream_folio import Folio
from . import paper_index as search, visual_terms as visual


@dataclass(frozen=True)
class Reading:
    visual: Folio
    original: object
    cuts: np.ndarray | None


def capture(source, *, camera=None, limit=4096):
    """An observed raster keeps its colors and cuts, even when the proposed print differs."""
    if isinstance(source, str):
        ink = visual.paint(source)
        data = ink
    elif isinstance(source, Folio):
        ink = source.strip_labels()
        data = ink
    elif isinstance(source, bytes) and source.startswith(b"eqglyph\x01"):
        from .visible_reply import Carrier

        reading = Carrier.receive(visual.lexicon(), source)
        if reading.corrections:
            raise ValueError("Corrupt glyph packet")
        ink = reading.ink
        data = ink
    else:
        if camera is None:
            raise ValueError("A photograph needs the local camera")
        from . import turn_reader as live

        if not live.photograph(source):
            raise ValueError("Use one picture, text or a glyph stream")
        with camera.lock, live.torch.inference_mode():
            field = live.Page(camera.system, source)
            if field.n > limit:
                raise ValueError("Too many observed glyphs")
            if not field.photo:
                ink = field.field.stream(0, field.n, proposed=True)
                return Reading(ink.strip_labels(), ink, None)
            observed = field.observe(camera.gap).original
            cuts = np.column_stack(
                (observed.boxes, observed.choices, np.zeros(field.n, dtype=int))
            ).astype("<i4")
            cuts[list(field.extra), 5] = 1
            ink = observed.stream(0, field.n, proposed=True).strip_labels()
            return Reading(ink, source, cuts)
    if not 1 <= len(ink) <= limit:
        raise ValueError("Visual field is outside the length limit")
    return Reading(ink, data, None)


def decode(path, sha, *, dual, device="cpu"):
    from .paper_routes import Predictor
    import torch
    from safetensors.torch import load

    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != sha:
        raise ValueError("Article weights do not match release")
    net = Predictor(dual)
    net.load_state_dict(load(raw), strict=True)
    if not all(torch.isfinite(t).all() for t in net.parameters()):
        raise ValueError("Nonfinite article parameters")
    return net.eval().requires_grad_(False).to(device)


def classify(net, pair, question, regions):
    """Compute one document-local score per segment. Mask unavailable slots before ranking."""
    if net is None:
        return pair[:, 0].copy()
    import torch

    device = next(net.parameters()).device
    with torch.inference_mode():
        p, q, x = (
            torch.from_numpy(v).unsqueeze(0).to(device)
            for v in (pair, question, regions)
        )
        out = net(p, q, x)[0][0].cpu().numpy().copy()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite relevance scores")
    return out


def project(field):
    return visual.measure(field.visual) if field is not None else None


class Document:
    def __init__(self, fields, readings):
        self.sources = tuple(readings)
        self.index = search.Index(fields, [project(r) for r in self.sources])

    @classmethod
    def collect(cls, parts, *, camera=None):
        rows = tuple(parts)
        return cls(
            [f for f, x in rows],
            [capture(x, camera=camera, limit=2048) for f, x in rows],
        )

    def features(self, query):
        question = project(query)
        return (
            self.index.compare(question),
            search.sketch(question),
            self.index.vectors,
        )

    def choose(self, scores, k=5):
        return search.rank(scores, self.index.fields, self.index.valid, k)

    def find(self, source, *, model=None, camera=None, k=5):
        q = capture(source, camera=camera, limit=256)
        return self.choose(classify(model, *self.features(q)), k)

    def read(self, reader, candidate, query):
        """Use the same original region, reset state and ask a single question."""
        t = self.sources[candidate.location]
        if t is None or candidate.field != self.index.fields[candidate.location]:
            raise ValueError("Unavailable source")
        response = reader.open(t.original).ask(query.original)
        if (
            response.turns != 1
            or response.previous
            or response.combined != len(query.visual)
        ):
            raise ArithmeticError("Digression from a single-query comparison")
        if not math.isfinite(response.output.probability):
            raise ArithmeticError
        return response
