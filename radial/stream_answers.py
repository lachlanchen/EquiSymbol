"""A probability law on replies consisting of original picture addresses.

At each frame the two distinguished rows are blank and the entire column.
All named actions are supplied by the current page. The mass of an answer
sums over any number of paths through the same visible response.
"""

from __future__ import annotations
from dataclasses import dataclass
from heapq import heappop, heappush
import math
import numpy as np
import torch
from torch import nn

from .stream_drawing import Memory, events, resolve, Selection, SIZE

FRAMES = 256
BUDGET = 256


def grouped(path, indices, order):
    names = events([0 if k == 1 else k for k in path])
    return resolve(names or ((1,) if 1 in path else ()), indices, order)


def _node(blank, last):
    return blank, last, float(blank[-1] + last[-1])


@dataclass(frozen=True)
class Mode:
    ids: tuple[int, ...]
    mass: float
    competitor: float
    expanded: int
    resolved: bool
    unseen: float
    column_alias: float


class Answers:
    """Disjoint first-arrival bounds with a special alias for the column.

    The recurrence uses doubles. A resolved search has no unexamined
    competitor at the computed maximum, up to floating-point arithmetic.
    """

    def __init__(self, prob, indices, order=None):
        p = np.asarray(prob, dtype=np.float64)
        ids = tuple(indices)
        order = ids if order is None else tuple(order)
        if (
            not 1 <= len(ids) <= 128
            or p.ndim != 2
            or not 1 <= len(p) <= FRAMES
            or p.shape[1] != 2 + len(ids)
        ):
            raise ValueError("Need a short question and visible addresses")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("Expected source indices")
        resolve((), ids, order)
        if not np.isfinite(p).all() or (p < 0).any() or np.max(abs(p.sum(1) - 1)) > 2e-6:
            raise ValueError("Expected a frame distribution")
        p = p / p.sum(1)[:, None]
        self.order = order
        self.column = ids
        self.pos = {i: j for j, i in enumerate(order)}
        self.p = p
        self.d = p[:, 0] + p[:, 1]
        self.names = p[:, 2:]
        self.root = _node(np.r_[1.0, np.cumprod(self.d)], np.zeros(len(p) + 1))
        # Carry two disjoint path classes. Avoid subtraction of tiny masses.
        pure, whole, word = 1.0, 0.0, 0.0
        for t, (a, b) in enumerate(p[:, :2].tolist()):
            word += (pure + whole) * float(self.names[t].sum())
            whole = whole * (a + b) + pure * b
            pure *= a
        self.empty, self.legend, self.word = pure, whole, word

    @classmethod
    def logits(cls, mem, scores):
        return cls(scores.detach().cpu().double().softmax(-1).numpy(), mem.indices, mem.order)

    def _child(self, parent, old, new):
        """Advance once at the frame where the prefix is first completed."""
        pre, active, _ = parent
        allow = pre if old == new else pre + active
        symbol = self.names[:, self.pos[new]]
        arrival = symbol * allow[:-1]
        band = np.zeros((2, len(self.p) + 1))
        k = v = 0.0
        for t, (hit, p, q) in enumerate(zip(arrival.tolist(), symbol.tolist(), self.d.tolist()), 1):
            k, v = (k + v) * q, hit + v * p
            band[0, t], band[1, t] = k, v
        return _node(*band)

    def _extend(self, parent, old):
        """Total mass of every possible child prefix, including extensions."""
        pre, active, _ = parent
        bound = (pre[:-1] + active[:-1]) @ self.names
        if old is not None:
            j = self.pos[old]
            bound[j] = pre[:-1] @ self.names[:, j]
        return bound

    def named(self, response):
        """Mass of paths with a named event and this exact collapsed reply."""
        ids = tuple(response)
        if not ids or len(ids) > len(self.p) or any(i not in self.pos for i in ids):
            return 0.0
        node = self.root
        old = None
        for j in ids:
            node = self._child(node, old, j)
            old = j
            if not np.any(node[0]) and not np.any(node[1]):
                return 0.0
        return node[2]

    def mass(self, response):
        ids = tuple(response)
        if not ids:
            return self.empty
        return self.named(ids) + (self.legend if ids == self.column else 0.0)

    def greedy(self):
        return grouped(self.p.argmax(-1).tolist(), self.column, self.order)

    def by_type(self):
        """Highest mass type, then greedy named decoding if required."""
        k = int(np.argmax((self.empty, self.legend, self.word)))
        if k == 0:
            return ()
        if k == 1:
            return self.column
        # Force a name if the best frame path has none, minimizing the
        # change in folded log probability among paths with one such frame.
        named = np.column_stack([self.d, self.names])
        raw = named.argmax(1)
        if not raw.any():
            t, j = np.unravel_index(np.argmax(self.names / self.d[:, None]), self.names.shape)
            raw[t] = 1 + j
        return tuple(self.order[i - 1] for i in events(raw.tolist()))

    def search(self, budget=BUDGET):
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 <= budget <= BUDGET:
            raise ValueError("Invalid search budget")
        alias = self.named(self.column)
        known = {(): self.empty, self.column: self.legend + alias}
        # Greedy supplies an inexpensive lower bound. Its mass is already
        # complete even when the corresponding prefix remains on the heap.
        seed = self.greedy()
        if seed not in known:
            known[seed] = self.named(seed)
        best = max(known.values())
        queue = []

        def add(pre, node):
            bounds = self._extend(node, pre[-1] if pre else None)
            for a, b in zip(self.order, bounds.tolist()):
                if b > 0.0:
                    heappush(queue, (-b, pre + (a,), node))

        add((), self.root)
        n = 0
        while queue and n < budget:
            # A small cushion keeps near ties available for inspection.
            if -queue[0][0] < best * (1 - 1.0e-12):
                break
            _, ids, parent = heappop(queue)
            leaf = self._child(parent, ids[-2] if len(ids) > 1 else None, ids[-1])
            n += 1
            if ids not in known:
                known[ids] = leaf[2]
                best = max(best, leaf[2])
            if len(ids) < len(self.p):
                add(ids, leaf)
        bound = -queue[0][0] if queue else 0.0
        rank = sorted(known.items(), key=lambda x: (-x[1], x[0]))
        winner, mass = rank[0]
        if not 0.0 < mass < 1.0 + 2e-12 or not math.isfinite(mass):
            raise ArithmeticError("Use a shorter sequence")
        return Mode(winner, mass, max(bound, rank[1][1]), n, bound < best * (1 - 1.0e-12), bound, alias)


@dataclass(frozen=True)
class Composite(Selection):
    mode: Mode
    scheme: str
    answer_mass: float

    def receipt(self):
        from dataclasses import asdict

        return dict(
            super().receipt(), search=asdict(self.mode), scheme=self.scheme, answer_mass=self.answer_mass
        )


def respond(memory: Memory, signals, scheme="mass", edit=None):
    """Use the real Walsh field before addressing any image. Never return
    unexamined answers on search exhaustion.
    """
    field, scores = memory.keys.predict(signals, edit)
    paths = tuple(scores.argmax(-1).tolist())
    law = Answers.logits(memory, scores)
    mode = law.search()
    program = None
    if scheme == "mass":
        if not mode.resolved:
            return None
        result = mode.ids
    elif scheme == "greedy":
        result = law.greedy()
    elif scheme == "type":
        result = law.by_type()
    elif scheme == "frame":
        program = events(paths)
        result = resolve(program, memory.indices, memory.order)
    else:
        raise ValueError("Unknown selection objective")
    if program is None:
        program = (1,) if result == memory.indices else tuple(2 + law.pos[i] for i in result)
    assert resolve(program, memory.indices, memory.order) == result
    bank, words = memory.source.pointers(result)
    visual, changed = memory.source.dereference(bank, words)
    if any(changed) or visual.fingerprint != memory.source.take(result).fingerprint:
        raise RuntimeError("Bad physical selection")
    gap = same = None
    if edit is None:
        direct = signals.detach().cpu().double() @ memory.raw.T
        gap = float((direct - scores).abs().max())
        same = paths == tuple(direct.argmax(-1).tolist())
    return Composite(
        memory.source,
        field,
        scores,
        paths,
        program,
        result,
        visual,
        bank,
        words,
        gap,
        same,
        mode,
        scheme,
        law.mass(result),
    )


class Conv(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.body = nn.Conv1d(width, width, 5, padding=2 * d, dilation=d)
        self.apply_out = nn.Linear(width, width)

    def forward(self, x, mask):
        y = self.norm(x) * mask
        y = self.body(y.transpose(1, 2)).transpose(1, 2)
        return x + self.apply_out(torch.nn.functional.gelu(y))


class Narrow(nn.Module):
    """Width-32 ablation with the same view, context and prediction task."""

    def __init__(self, dim):
        super().__init__()
        self.mode = "ink"
        self.dim = dim
        self.words = 0
        self.initial = nn.Linear(SIZE**2, 32)
        self.scale = nn.LayerNorm(32)
        self.blocks = nn.ModuleList(Conv(32, d) for d in (1, 2, 4))
        self.final = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, dim + 2))

    def forward(self, question, lengths):
        x = self.scale(self.initial(question.flatten(2)))
        mask = (torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]).to(x.dtype)
        for block in self.blocks:
            x = block(x, mask[..., None])
        return self.final(x)
