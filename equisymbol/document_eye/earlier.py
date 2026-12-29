"""Suggest the modern subject of one or two older drawings.

The learned coefficients only compare responses of visual readers. The
printed heading and all other drawings are out of view during a query.
The predicted spelling and the visible sources have separate return tapes.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from radial import stream_example_bank as bank, stream_open_sign as atlas
from radial.ilm.tokens import lexicon
from radial.stream_column import _prob
from radial.stream_folio import Folio, png
from equisymbol.visual_dialogue import print_run, reading
from equisymbol.visible_reply import Carrier
from . import history, plate_index, runtime

ROOT = Path(__file__).resolve().parents[2]
SIGN = "eb8a5174d545ce5a1012d03dc80df3e6323dcc32e2b3bd0aa9ff2efba0e32ce4"
TYPE = "EquiSymbol/EarlyReadings/1"
LEARNED = 15


def features(channels):
    """Shape (3, drawings, names). No channel may see an individual name."""
    p = np.asarray(channels, dtype=np.float64)
    if (
        p.ndim != 3
        or p.shape[0] != 3
        or p.shape[1] not in (1, 2)
        or not p.shape[-1]
        or not np.isfinite(p).all()
        or np.any(p < 0)
    ):
        raise ValueError("Invalid early drawing channels")
    peak = p.max(-1, keepdims=True)
    ratios = np.divide(p, peak, out=np.zeros_like(p), where=peak > 0)
    log = np.log1p(p.shape[-1] * p)
    best = ratios.max(1)
    parts = []
    for j in range(3):
        parts.extend((log[j].mean(0), log[j].max(0), ratios[j].mean(0), best[j]))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        parts.append(np.minimum(best[a], best[b]))
    return np.ascontiguousarray(np.stack(parts, axis=1))


def mix(probabilities):
    """Abstaining views contribute no vote. All missing votes give no reading."""
    a = np.asarray(probabilities, dtype=np.float64)
    b = a.reshape(-1, a.shape[-1]).sum(axis=0)
    s = b.sum()
    return b / s if s > 0 else b


def checked(weights):
    x = np.asarray(weights, dtype=np.float64)
    if x.shape != (LEARNED,) or not np.isfinite(x).all():
        raise ValueError("Invalid drawing coefficients")
    return x


def symbols(data):
    if isinstance(data, bytes) and data.startswith(bank.TAPE):
        data = reading.opaque(data)
    if isinstance(data, Folio):
        if len(data) not in (1, 2):
            raise ValueError("Use a stream of one or two early drawings")
        seq = data.cells
    else:
        seq = data if isinstance(data, (list, tuple)) else (data,)
        if len(seq) not in (1, 2):
            raise ValueError("Supply one drawing, or two of the same character")
    return Folio(tuple(bank.one(cell) for cell in seq))


def separate(camera, page):
    leaf, record = history.observe(camera, page)
    return (history.column(leaf) if leaf.status == "ready" else None), record


def render(stream):
    wire = Carrier.make(lexicon(), stream)
    pic, boxes = print_run.proof(stream)
    data = png(pic)
    runtime.verify(wire.payload, data, boxes, stream)
    return (
        dict(
            fingerprint=stream.fingerprint,
            boxes=[list(b) for b in boxes],
            encoded=sha256(wire.payload).hexdigest(),
            image=sha256(data).hexdigest(),
            symbols=list(wire.addresses),
            unknown=len(wire.unidentified),
        ),
        wire.payload,
        data,
    )


class Reader:
    def __init__(self, column, eye, directions, labels, weights=None):
        labels = tuple(labels)
        if (
            len(labels) != len(directions.centers)
            or len(set(labels)) != len(labels)
            or any(not isinstance(i, str) or len(i) != 1 for i in labels)
        ):
            raise ValueError("Wrong enrollment order")
        self.column = column
        self.names = tuple(sorted(set(column.names) | set(labels)))
        self.eye = eye
        self.dictionary = directions
        self.labels = labels
        order = {n: j for j, n in enumerate(self.names)}
        self.head = np.array([order[v] for v in column.names])
        self.enrolled = np.array([order[v] for v in labels])
        self.weights = None if weights is None else checked(weights)

    @classmethod
    def optical(cls, labels, weights=None):
        cfg = bank.manifest(ROOT, SIGN)["global"]
        eye = bank.restore(ROOT, "all", cfg)
        payload = (ROOT / bank.PATH / "directions.u3").read_bytes()
        if sha256(payload).hexdigest() != cfg["files"]["directions.u3"]:
            raise ValueError("Directions changed")
        return cls(plate_index.model(), eye, atlas.Dictionary(payload), labels, weights)

    @classmethod
    def load(cls, path, expected):
        raw = Path(path).read_bytes()
        if not expected or sha256(raw).hexdigest() != expected:
            raise ValueError("Unauthenticated cross-script reader")
        data = json.loads(raw)
        if data["format"] != TYPE or data["sign"] != SIGN:
            raise ValueError("Wrong reading release")
        self = cls.optical(data["labels"], data["weights"])
        if self.column.basis != data["column"] or self.weights is None:
            raise ValueError("Optical alphabet changed")
        return self

    def later(self, observations):
        v = np.zeros(len(self.names), dtype=np.float64)
        v[self.head] = _prob(observations.features() @ self.column.weights)
        return v

    def observe(self, drawings):
        strip = symbols(drawings)
        measures = self.column.measure(strip)
        p = np.zeros((3, len(strip), len(self.names)), dtype=np.float64)
        p[0][:, self.head] = measures.signs
        p[1][:, self.head] = measures.lines
        for j, item in enumerate(strip.cells):
            v = bank.observe(self.eye, item).feature
            if v is None:
                p[:, j] = 0
            else:
                scores = self.dictionary.centers @ atlas.unit(v)
                p[2, j, self.enrolled] = _prob(scores.astype(np.float64) * atlas.SCALE)
        return strip, measures, p

    def ranked(self, p, k=5):
        if (
            p.shape != (len(self.names),)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or k <= 0
        ):
            raise ValueError("Invalid distribution")
        return [
            dict(text=self.names[i], probability=float(p[i]))
            for i in np.argsort(-p, kind="stable")[:k]
            if p[i] > 0
        ]

    def predict(self, data):
        if self.weights is None:
            raise ValueError("Load the learned coefficients first")
        strip, _, channels = self.observe(data)
        votes = _prob(features(channels) @ self.weights) if channels.any() else None
        return strip, self.ranked(votes) if votes is not None else []

    def read(self, data):
        strip, candidates = self.predict(data)
        src, tape, raw = render(strip)
        files = {"drawings.eqg": tape, "drawings.png": raw}
        status = "suggestion" if candidates else "abstain"
        answer = None
        if candidates:
            answer, wire, img = render(reading.spelled(candidates[0]["text"]))
            files.update({"reading.eqg": wire, "reading.png": img})
        return runtime.Envelope(
            dict(
                format=TYPE,
                status=status,
                source=src,
                answer=answer,
                suggestions=candidates,
                sha256={k: sha256(v).hexdigest() for k, v in files.items()},
            ),
            files,
        )
