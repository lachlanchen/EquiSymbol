"""Ask a question of one page and recover the ink and locations behind a number."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Folio
from . import direct_reader
from . import number_places as g
from . import numerical_vision as m
from . import turn_reader
from . import window_reader as w
from .evidence_reader import EvidenceReader
from .phrase_system import load_part
from .visible_reply import Carrier

INDEX = "b78264c07b8d3c9ff3835eae39f337c08c4bae83e849ed590af4bfd08df7749e"
PASS = ("ordinary", "masked", "single")


def attachment(length, question, places):
    """Use the half-open, disjoint partition of legal starts."""
    views = w.windows(length, question)
    slots = []
    for p in places:
        (k,) = [i for i, v in enumerate(views) if v.first <= p.start < v.stop]
        if not views[k].origin <= p.start < p.stop <= views[k].end:
            raise ArithmeticError("An operand straddled the visual overlap")
        start = question + p.start - views[k].origin
        slots.append((k, start, start + p.stop - p.start - 1))
    return slots


def tensors(view, dictionary, places, device):
    q = len(view.question)
    n = len(view.keys) - q
    rows = list(view.fields())
    sizes = np.array([(q, part.size) for part, _ in rows], dtype="i8")
    keys = np.concatenate([a[0] for _, a in rows])
    grouped = dictionary.group(keys, sizes)
    shapes = np.array([p.bounds for p, _ in rows], dtype="i8")
    nrows = len(rows)
    t = max(sizes.sum(1))
    marks = np.zeros((nrows, t), dtype="i8")
    layout = np.zeros((nrows, t, 18), dtype="f4")
    optics = torch.zeros((nrows, t, 384), device=device)
    current = 0
    for i, (_, (_, obs, detail, stepq)) in enumerate(rows):
        total = int(sizes[i].sum())
        assert q == stepq and 0 < total <= 960
        marks[i, :total] = grouped.owners[current : current + total]
        layout[i, :total] = detail
        optics[i, :total] = obs
        current += total

    def tensor(x):
        return torch.as_tensor(x, device=device)

    phrases = tensor(grouped.words[:, : int(grouped.lengths.max())].astype("i8"))
    field = m.Field(phrases, tensor(marks), optics, tensor(layout), tensor(sizes))
    page = tensor(np.arange(nrows)[None, :])
    v = np.zeros((1, g.MAXIMUM, 3), dtype="i8")
    v[:, :, 0] = -1
    h = np.zeros((1, g.MAXIMUM, g.ORDER_DIM), dtype="f4")
    rest = np.zeros((1, g.MAXIMUM), dtype=bool)
    if places:
        loc = attachment(n, q, places)
        values = [p.value for p in places]
        h[0, : len(loc)] = g.ranks(values)
        v[0, : len(loc)] = loc
        rest[0, : len(loc)] = np.asarray(values) <= g.PERCENT
    scene = m.Scene(page, *tensor(v).unbind(2), tensor(h), tensor(rest))
    return field, tensor(shapes), scene


@dataclass(frozen=True)
class Distribution:
    # A global interval is coded as start*96 + length-1.
    at: int
    quote_mass: float
    branches: np.ndarray
    weights: tuple

    def choose(self, values, mode="ordinary"):
        if mode not in PASS:
            raise ValueError("Unknown calculation")
        return g.choose(
            (self.at, self.quote_mass, self.branches[0]),
            self.weights,
            values,
            execute=mode != "masked",
            pool=mode != "single",
        )


def forecasts(result, scene):
    # Transfer at most the best physically owned interval from each window.
    # No span selected in another window has the same physical start.
    peak, site = result.log_quote.max(-1)
    count = len(result.log_kind)
    n = scene.page.shape[1]
    readout = [peak.cpu().numpy(), site.cpu().numpy()]
    small = torch.cat(
        [x.float() for x in (result.log_kind, result.log_view, *result[3:])], 1
    )
    if not bool(torch.isfinite(small.exp()).all()):
        raise FloatingPointError("Non-finite decision")
    a = small.double().exp().cpu().numpy()
    ends = (6, 6 + n, 6 + n + g.LITERALS)
    branches, looks, banks, more = np.split(a, ends, axis=1)
    read, rest, add, diff = np.split(
        more, [g.MAXIMUM, 2 * g.MAXIMUM, 2 * g.MAXIMUM + g.MAXIMUM**2], axis=1
    )
    view = scene.page.cpu().numpy()
    assert view.shape == (count, n)
    mass = looks * np.exp(readout[0][view].astype("f8"))
    best = mass.argmax(1)
    row = np.arange(count)
    chosen = readout[1][view[row, best]]
    width = (scene.view >= 0).sum(1).cpu().numpy()
    return [
        (
            int(best[i]),
            int(chosen[i]),
            float(branches[i, 0] * mass[i, best[i]]),
            branches[i],
            (
                banks[i] * branches[i, 1],
                read[i, :k] * branches[i, 2],
                rest[i, :k] * branches[i, 3],
                add[i].reshape(g.MAXIMUM, g.MAXIMUM)[:k, :k] * branches[i, 4],
                diff[i].reshape(g.MAXIMUM, g.MAXIMUM)[:k, :k] * branches[i, 5],
            ),
        )
        for i, k in enumerate(width)
    ]


def distribution(q, n, record):
    best, local, confidence, parent, weights = record
    part = w.windows(n, q)[best]
    i, r = divmod(local, m.INTERVAL)
    left = part.origin + i - q
    if not (part.first <= left < part.stop and left + r < part.end):
        raise ArithmeticError("Selected a non-owned output")
    prob = parent[0] + sum(v.sum() for v in weights)
    if not abs(prob - 1) < 2.0e-5 or not 0 < confidence <= parent[0] + 1.0e-6:
        raise ArithmeticError("Invalid reply distribution")
    return Distribution(
        left * m.INTERVAL + r, min(confidence, float(parent[0])), parent, weights
    )


class Pen:
    def __init__(self, alphabet):
        self.cells = {s: alphabet.spelling.cell(s) for s in "0123456789.-"}
        if len(set(cell.rgba for cell in self.cells.values())) != len(self.cells):
            raise ValueError("Aliased output digit")

    def number(self, scaled):
        """Write integer and fractional digits directly from fixed-point arithmetic."""
        v = abs(int(scaled))
        unit, part = divmod(v, g.SCALE)

        def digits(x, places):
            strip = []
            while x or len(strip) < places:
                x, d = divmod(x, 10)
                strip.append(self.cells[chr(48 + d)])
            return list(reversed(strip))

        line = ([self.cells["-"]] if scaled < 0 else []) + digits(unit, 1)
        if part:
            tail = digits(part, 6)
            while tail[-1] is self.cells["0"]:
                tail.pop()
            line.extend([self.cells["."], *tail])
        return Folio(tuple(line)).strip_labels()


@dataclass(frozen=True)
class Operand:
    start: int
    stop: int
    units: int | None
    source: Folio
    proposed: Folio
    boxes: list | None


@dataclass(frozen=True)
class Answer:
    ink: Folio
    decision: g.Choice
    operands: tuple[Operand, ...]
    branches: tuple[float, ...]

    @property
    def operation(self):
        return g.NAMES[self.decision.kind]

    def packet(self):
        return Carrier.make(lexicon(), self.ink)


def answer(view, places, prediction, pen, mode="ordinary"):
    values = [place.value for place in places]
    decision = prediction.choose(values, mode)
    if decision.kind == g.QUOTED:
        start, extra = divmod(decision.slot, m.INTERVAL)
        selected = [g.Place(start, start + extra + 1, 0)]
    else:
        indices, total = g.witness(decision.kind, decision.slot, values)
        if total != decision.value:
            raise ArithmeticError("The selected witness gives a different result")
        selected = [places[i] for i in indices]
    evidence = []
    for p in selected:
        hit = view.quote(p.start, p.stop, decision.mass)
        evidence.append(
            Operand(
                p.start,
                p.stop,
                None if decision.kind == g.QUOTED else p.value,
                hit.evidence,
                hit.visual,
                hit.boxes,
            )
        )
    ink = (
        evidence[0].proposed
        if decision.kind == g.QUOTED
        else pen.number(decision.value)
    )
    return Answer(
        ink, decision, tuple(evidence), tuple(map(float, prediction.branches))
    )


def content(value):
    # Native IDs encode byte pieces, so a glyph boundary need not coincide
    # with a piece boundary. Dynamic addresses require their original EQG bank.
    if isinstance(value, (list, tuple)):
        return Pieces.native(list(value)).text
    if isinstance(value, Pieces):
        return value.text
    if isinstance(value, Carrier):
        return value.payload
    return value


def read_question(reader, question):
    question = content(question)
    if turn_reader.photograph(question):
        snap = turn_reader.Page(reader.system, question)
        if snap.n > w.QUESTION:
            raise ValueError("The pictured question exceeds 256 marks")
        return snap.observe(reader.gap).original.stream(0, snap.n, proposed=True)
    return reader.system.model.prepare(question).working.visual.strip_labels()


class Calculator:
    """One optical pass and one set of learned weights for every input type."""

    @classmethod
    @torch.inference_mode()
    def load(cls, path, *, pin, arm, device="cpu", index=None):
        if arm not in ("places", "order"):
            raise ValueError("Unknown comparison network")
        if sha256(Path(path).read_bytes()).hexdigest() != pin:
            raise ValueError("Unexpected weights")
        if index is None:
            index = direct_reader.ROOT / "evidence/stream-v1/direct-reader/cited.json"
        eye = direct_reader.load(index, pin=INDEX)
        raw = load_file(str(path))
        body = EvidenceReader(raw["base.book.codes"].shape[0], depth=12)
        model = m.Reader(body, order=arm == "order")
        load_part(model, raw)
        return cls(eye, model.to(device))

    @torch.inference_mode()
    def __init__(self, eye, model):
        self.model = model
        self.device = next(model.parameters()).device
        if model.training or any(a.requires_grad for a in model.parameters()):
            raise ValueError("Need a frozen model")
        system = eye.system
        self.eye = eye
        self.pen = Pen(lexicon().alphabet)
        self.dictionary = system.attention.lexicon
        # Release the earlier reading network once its optical layer and
        # physical grouping vocabulary have been separated.
        system.attention = SimpleNamespace(lexicon=self.dictionary)
        system.reader = None
        self.grammar = g.Projection(
            list(
                map(system._key, eye.system.model.prepare(g.KNOWN).working.visual.cells)
            )
        )

    @torch.inference_mode()
    def ask(self, source, question):
        with self.eye.lock:
            scene = turn_reader.Page(self.eye.system, content(source))
            view = scene.observe(read_question(self.eye, question))
            return self.inspect(view)[0]

    @torch.inference_mode()
    def inspect(self, view):
        q = len(view.question)
        n = len(view.keys) - q
        points = list(g.scan(self.grammar(view.keys[q:])))[: g.MAXIMUM]
        args = tensors(view, self.dictionary, points, self.device)
        raw = self.model(*args)
        (row,) = forecasts(raw, args[2])
        pred = distribution(q, n, row)
        return answer(view, points, pred, self.pen), points, pred
