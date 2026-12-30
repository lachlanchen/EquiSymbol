"""Native onset probabilities with teacher-forced visual feedback."""

import torch
from torch.nn import functional as F

from .first_mark import LIMIT
from .reading_on import filter as law


def prediction(x, prior, gen, jump, gate):
    """Separate a fresh drawing from all surviving physical addresses."""
    advanced = law.move(prior, x)
    fresh = 1 - gate * advanced.sum(-1)
    return fresh[:, None] * gen, fresh[:, None] * jump + gate[:, None] * advanced


def condition(x, gen, pointers, symbol):
    """Address posterior after observing the visible symbol, never a single witness."""
    match = pointers * ((x == symbol[:, None]) & (x > 0))
    visible = gen.gather(1, symbol[:, None])
    return match / (match.sum(-1, keepdim=True) + visible)


def visible(x, gen, pointers, capacity):
    """Sum every spelling, including symbols only found on this input."""
    base = F.pad(gen, (0, capacity - gen.size(1)))
    return base.scatter_add(1, x, pointers)


class Forecast:
    """Carry a separate hidden-position filter per request and mixed history.

    Re-evaluate the small causal writer at the whole visible prefix, in parallel
    with a proposed one-space continuation. Only update the filter for actual
    newly committed marks. The counterfactual space never enters that state.
    """

    def __init__(self, writer, readings, space):
        if (
            writer.training
            or not readings
            or any(r.size != writer.size for r in readings)
        ):
            raise ValueError("Use aligned visual observations and an evaluated writer")
        self.model = writer
        self.space = space
        self.capacity = max(len(r.bank) for r in readings)
        inputs = [r.x[0] for r in readings]
        self.x = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
        self.device = self.x.device
        signal = torch.nn.utils.rnn.pad_sequence(
            [r.signal[0] for r in readings], batch_first=True
        )
        self.memory = writer.prepare(self.x, signal)
        self.post = torch.zeros_like(self.x, dtype=torch.float64)
        self.prefixes = [() for _ in readings]

    def next(self, additions):
        if len(additions) != len(self.prefixes):
            raise ValueError("Changed live batch")
        prefix = [p + tuple(a) for p, a in zip(self.prefixes, additions, strict=True)]
        lengths = [len(p) for p in prefix]
        if max(lengths) > LIMIT or any(
            not isinstance(i, int)
            or isinstance(i, bool)
            or not 1 <= i < self.model.size
            for a in additions
            for i in a
        ):
            raise ValueError("Unknown feedback or oversized prefix")
        n = min(LIMIT + 1, max(lengths) + 2)
        y = torch.tensor(
            [(0, *p, *([self.space] * (n - 1 - len(p)))) for p in prefix],
            device=self.device,
        )
        a, b, g, _ = self.model.scores(self.memory, self.x, y)
        runs = sorted((len(z), k) for k, z in enumerate(additions))
        kmax = runs[-1][0]
        # Choose only the sites that still need to update the posterior and
        # the two sites that predict the visible onset. Other slots are padding.
        index = torch.tensor(
            [
                [
                    *range(len(p) - k, len(p)),
                    *([0] * (kmax - k)),
                    len(p),
                    min(LIMIT, len(p) + 1),
                ]
                for p, k in zip(prefix, map(len, additions), strict=True)
            ],
            device=y.device,
        )
        rows = torch.arange(len(y), device=y.device)[:, None]
        gen, jump, gate = law.proposal(
            a[rows, index], b[rows, index], g[rows, index], self.model.carry
        )
        gen, jump, gate = gen.double(), jump.double(), gate.double()
        post = self.post
        if kmax:
            count = torch.tensor(list(map(len, additions)), device=y.device)
            for j in range(kmax):
                literal, ptr = prediction(
                    self.x, post, gen[:, j], jump[:, j], gate[:, j]
                )
                mark = y[rows[:, 0], index[:, j] + 1]
                updated = condition(self.x, literal, ptr, mark)
                post = torch.where((count > j)[:, None], updated, post)
        self.post = post
        self.prefixes = prefix
        literal, ptr = prediction(self.x, post, gen[:, -2], jump[:, -2], gate[:, -2])
        first = visible(self.x, literal, ptr, self.capacity)
        possible = condition(self.x, literal, ptr, torch.full_like(y[:, 0], self.space))
        drawn, point = prediction(
            self.x, possible, gen[:, -1], jump[:, -1], gate[:, -1]
        )
        second = visible(self.x, drawn, point, self.capacity)
        if max(lengths) == LIMIT:
            # At the physical horizon only the stop decision can finish.
            # Release the guidance to q instead of querying an undefined state.
            boundary = torch.tensor([n == LIMIT for n in lengths], device=y.device)
            first[boundary] = 0
            second[boundary] = 0
            first[boundary, self.space] = 1
            second[boundary, self.space] = 1
        return first, second
