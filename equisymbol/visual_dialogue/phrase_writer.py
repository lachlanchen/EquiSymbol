"""An optical predictor can either compose four marks or bind a printed strip.

The only context representation is drawn by GapReader from marks. A bank
of target pictures and the analytic open product law share the same ink.
"""

from __future__ import annotations
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .gap_reader import GapReader, Shape

START = 30
COUNT = 4
METHODS = ("letters", "table", "binding", "mixture")
TEMPERATURE = 0.05


class Scores(NamedTuple):
    letters: torch.Tensor
    table: torch.Tensor | None
    binding: torch.Tensor
    gate: torch.Tensor


class Eye(NamedTuple):
    cells: torch.Tensor
    phrases: torch.Tensor


class Book:
    """Rows that leave identical sets of four marks have one common destination."""

    def __init__(self, images, items, classes, device):
        a = np.asarray(images)
        v = np.asarray(items, dtype=np.int64)
        if (
            a.dtype != np.uint8
            or a.ndim != 3
            or len(a) < classes
            or a[0].any()
            or not len(v)
            or v.shape != (len(v), COUNT)
            or v.min() <= 0
            or v.max() >= len(a)
        ):
            raise ValueError("Corrupt book")
        self.classes = classes
        self.device = torch.device(device)
        groups = {}
        for j, x in enumerate(v.tolist()):
            groups.setdefault(tuple(x), []).append(j)
        all_rows = list(groups.values())
        self.index = {k: i for i, k in enumerate(groups)}
        self.n = len(groups)
        self.terms = len(v)
        self.first = torch.as_tensor([u[0] for u in all_rows], device=device)
        self.slots = torch.as_tensor(
            [self.index[tuple(x)] for x in v.tolist()], device=device
        )
        self.pixels = torch.tensor(a, device=device, dtype=torch.uint8)
        self.library = torch.tensor(v, device=device)
        self.words = self.library.index_select(0, self.first)
        self.closed = (self.words < classes).all(1)
        self.recognised = torch.where(self.words < classes, self.words, 0)
        self.aliases = None
        if self.n != len(v):
            pad = max(len(g) for g in all_rows)
            self.aliases = torch.tensor(
                [u + [len(v)] * (pad - len(u)) for u in all_rows], device=device
            )

    @classmethod
    def open(cls, book, face, classes, device):
        if face not in (0, 1):
            raise ValueError("Unknown font")
        return cls(
            book["pictures" + str(face)], book["phrases" + str(face)], classes, device
        )

    def pool(self, z):
        if z.ndim != 2 or z.shape[1] != self.terms:
            raise ValueError("Missing binding scores")
        log_mass = z.log_softmax(1)
        if self.aliases is None:
            return log_mass
        values = F.pad(log_mass, (0, 1), value=-torch.inf)
        return torch.logsumexp(values[:, self.aliases], dim=-1)


class Binding(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(d, 64), nn.SiLU())
        self.hidden = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256)
        )
        self.context = nn.Linear(d, 256)

    def pictured(self, retina, addresses):
        # Project once per distinct physical shape, including non-alphabet marks.
        letters = self.local(retina)
        x = letters[addresses].flatten(1)
        return F.normalize((x + self.hidden(x)).float(), dim=-1, eps=1e-7)

    def forward(self, boundary, keys):
        prediction = F.normalize(self.context(boundary).float(), dim=-1, eps=1e-7)
        return (prediction @ keys.T).float() / TEMPERATURE


class Writer(nn.Module):
    def __init__(self, terms, shape=Shape(), *, with_table=True):
        super().__init__()
        if terms <= 0 or shape.steps != 64:
            raise ValueError("A nonempty bank and a 64-position layout are required")
        self.reader = GapReader(shape)
        self.table = nn.Linear(shape.width, terms) if with_table else None
        self.binding = Binding(shape.width)
        self.gate = nn.Linear(shape.width, 1)
        for layer in (self.binding, self.gate, self.table):
            if layer is not None:
                layer.apply(self.reader._init)

    def inventory(self):
        sizes = {
            k: sum(v.numel() for v in layer.parameters()) if layer else 0
            for k, layer in (
                ("reader", self.reader),
                ("table", self.table),
                ("binding", self.binding),
                ("gate", self.gate),
            )
        }
        assert sum(sizes.values()) == sum(v.numel() for v in self.parameters())
        return sizes

    def eye(self, book):
        cells = self.reader.look(book.pixels)
        return Eye(cells, self.binding.pictured(cells, book.library))

    def forward(self, field, book, state=None):
        if field.ndim != 2 or field.shape[1] != 64:
            raise ValueError("Shape [N,64] required")
        eye = self.eye(book) if state is None else state
        net = self.reader
        field = hidden(field)
        pad = field == book.classes
        images = eye.cells[torch.where(pad, 0, field)]
        left, right = net.directions(images, pad)

        def link(x, y):
            return net.out_norm(F.silu(net.bind(torch.cat((x, y), -1))))

        zone = slice(START, START + COUNT)
        context = link(left[:, START], right[:, START + COUNT - 1])
        ordinary = net.output(link(left[:, zone], right[:, zone])).float()
        return Scores(
            ordinary,
            self.table(context).float() if self.table is not None else None,
            self.binding(context, eye.phrases),
            self.gate(context).flatten().float(),
        )


def combine(log_independent, log_phrase, gate):
    return torch.logaddexp(
        F.logsigmoid(gate) + log_phrase, F.logsigmoid(-gate) + log_independent
    )


def observe(output, book, labels):
    """Training loss per address. The mixture sees real ink even where the alphabet runs out."""
    if output.table is None:
        raise ValueError("Training requires all comparison heads")
    logs = output.letters.log_softmax(-1)
    slots = book.slots[labels]

    def selected(values):
        return book.pool(values).gather(1, slots[:, None]).flatten()

    table = selected(output.table)
    image = selected(output.binding)
    native = book.recognised[slots]
    glyphs = logs.gather(2, native.unsqueeze(2)).squeeze(2)
    joint = glyphs.sum(-1).masked_fill(~book.closed[slots], -torch.inf)
    mix = combine(joint, image, output.gate)
    return -torch.stack((glyphs.mean(-1), table, image, mix), dim=1)


class Posterior(NamedTuple):
    marks: torch.Tensor
    table: torch.Tensor | None
    binding: torch.Tensor
    combined: torch.Tensor
    weight: torch.Tensor
    product: torch.Tensor
    best: torch.Tensor
    additional: torch.Tensor


def posterior(output, book):
    """Full logs on each bank surface and the free product maximizer.

    additional is the standalone contribution of one free strip. If that
    strip already belongs to the bank the corresponding bank mass is
    greater or tied, and only the bank position counts as an address.
    """
    probs = output.letters.double().log_softmax(-1)
    single, mark = probs.max(-1)
    weight = output.gate.double()
    text = book.pool(output.table.double()) if output.table is not None else None
    binding = book.pool(output.binding.double())
    logs = sum(
        probs[:, j, :].index_select(1, book.recognised[:, j]) for j in range(COUNT)
    )
    logs = logs.masked_fill(~book.closed.view(1, -1), -torch.inf)
    combined = combine(logs, binding, weight[:, None])
    extra = sum(single[:, j] for j in range(COUNT)) + F.logsigmoid(-weight)
    return Posterior(probs, text, binding, combined, weight, logs, mark, extra)


def top(distribution, book):
    """Mixture ties prefer a bank address. Each returned entry is four physical marks."""
    candidates = distribution
    score, mixed = candidates.combined.max(1)
    additional = candidates.additional > score
    title = torch.where(additional[:, None], candidates.best, book.words[mixed])
    result = {
        "letters": candidates.best,
        "binding": book.words[candidates.binding.argmax(1)],
        "mixture": title,
    }
    if candidates.table is not None:
        result["table"] = book.words[candidates.table.argmax(1)]
    return result


def options(distribution, items, slots, classes):
    """Assign exact log masses to externally presented strips, after free decoding.

    items shape [B,10,4]. A missing bank index is -1. A visible
    candidate with an unknown mark still differs from an open answer.
    """
    if (
        items.shape != (*slots.shape, 4)
        or slots.ndim != 2
        or slots.shape[0] != len(distribution.best)
    ):
        raise ValueError("Need distinct options per question")
    known = (items > 0) & (items < classes)
    safe = torch.where(known, items, 0)
    independent = sum(
        distribution.marks[:, j].gather(1, safe[:, :, j]) for j in range(4)
    )
    independent = independent.masked_fill(~known.all(-1), -torch.inf)

    def bank(a):
        return a.gather(1, slots.clamp_min(0)).masked_fill(slots < 0, -torch.inf)

    q = bank(distribution.binding)
    result = dict(
        letters=independent,
        binding=q,
        mixture=combine(independent, q, distribution.weight[:, None]),
    )
    if distribution.table is not None:
        result["table"] = bank(distribution.table)
    return result


def margins(distribution, book, answers=None):
    """Differences between the top two *different* strips in log probability.

    Apart from the bank and the product optimum, the best remaining
    candidate can only matter if it differs at one site from the product
    optimum. For any multi-site change restoring all but one site cannot
    lower product mass. A bank entry at that site receives at least as
    much probability, and is compared with its complete pooled score.
    """
    if book.n < 2:
        raise ValueError("Need two distinct observed outputs")
    d = distribution
    x = top(d, book) if answers is None else answers
    values = d.marks.topk(2, -1).values
    gaps = values[:, :, 0] - values[:, :, 1]
    gap = gaps.amin(-1)
    mixture = x["mixture"]
    # Include each in-book surface once. For the independent path below,
    # avoid relying on an arbitrary tie order from topk.
    coincides = (mixture == d.best).all(-1)
    bank_selected = (mixture[:, None, :] == book.words[None, :, :]).all(-1)
    personal = d.combined.masked_fill(~bank_selected, -torch.inf).amax(1)
    owner = torch.where(bank_selected.any(1), personal, d.additional)
    bank_rival = d.combined.masked_fill(bank_selected, -torch.inf).amax(1)
    free_rival = d.additional - torch.where(coincides, gap, 0.0)
    runner = torch.maximum(bank_rival, free_rival)

    def delta(prob):
        high = prob.topk(2, dim=-1).values
        return high[:, 0] - high[:, 1]

    result = dict(
        letters=gap, binding=delta(d.binding), mixture=(owner - runner).clamp_min(0)
    )
    if d.table is not None:
        result["table"] = delta(d.table)
    return result


def prior(reader, field, state, classes):
    field = hidden(field)
    pad = field == classes
    figures = state[torch.where(pad, 0, field)]
    where = torch.arange(START, START + COUNT, device=field.device)
    return reader.given(figures, pad, where[None, :].expand(len(field), -1)).float()


def hidden(field):
    """The target gap is never an input even if called on a filled strip."""
    return torch.cat(
        (
            field[:, :START],
            torch.zeros_like(field[:, START : START + COUNT]),
            field[:, START + COUNT :],
        ),
        1,
    )
