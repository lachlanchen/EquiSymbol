"""An on-demand regular simplex for a page of original drawings.

No language-level string is involved in recovering a picture. Only a reserved
port recovered through Pen.step can feed a page code into the next position.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import inline, network, prompt

MODES = ("index", "page")
EPS = 1e-12
FEEDBACK = 0.25


@lru_cache(maxsize=inline.N)
def helmert(n):
    if not 1 <= n <= inline.N:
        raise ValueError("Expected one through nine rows")
    a = np.zeros((n - 1, n), np.float64)
    for k in range(1, n):
        a[k - 1, :k] = 1
        a[k - 1, k] = -k
        a[k - 1] /= math.sqrt(k * (k + 1))
    a.flags.writeable = False
    return a


def polar(x):
    """Return centered polar rows, or None on rank loss."""
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid row vectors")
    h = helmert(len(x))
    if len(x) == 1:
        return np.zeros_like(x)
    f = h @ x
    w, a = np.linalg.eigh(f @ f.T)
    if w[0] <= EPS * w[-1]:
        return None
    return h.T @ (a / np.sqrt(w)) @ (a.T @ f)


def base(digits, n):
    u = polar(digits[:n])
    if u is None or len(u) != n:
        raise ValueError("Degenerate printed numbers")
    return u


def combine(u, x, *, shift=False):
    """Project the page contrast onto the orthogonal complement of the digits."""
    if u.shape != x.shape:
        raise ValueError("Expected one visual row per legal number")
    x = np.asarray(x, np.float64)
    v = polar(x - (x @ u.T) @ u)
    # When input lies entirely in the span of the printed numbers, the
    # floating point projection can consist of noise of order machine epsilon.
    if v is None or (len(u) > 1 and np.max(np.abs(v @ u.T)) > 1e-6):
        return u, True
    if shift:
        v = np.roll(v, 1, axis=0)
    return (u + v) / math.sqrt(2), False


def weights(size, boxes, grid):
    """Exact rectangular overlaps in native page coordinates, row major."""
    w, h = map(int, size)
    t, gh, gw = map(int, grid)
    if (
        t != 1
        or gh % 2
        or gw % 2
        or min(w, h, gh, gw) <= 0
        or not 1 <= len(boxes) <= inline.N
    ):
        raise ValueError("Expected a single measured page with merged cells")
    rx = np.linspace(0, w, gw // 2 + 1)
    ry = np.linspace(0, h, gh // 2 + 1)
    result = []
    for left, y, r, b in boxes:
        if not (0 <= left < r <= w and 0 <= y < b <= h):
            raise ValueError("Invalid original rectangle")
        dx = np.maximum(0, np.minimum(r, rx[1:]) - rx[:-1])
        dy = np.maximum(0, np.minimum(b, ry[1:]) - np.maximum(y, ry[:-1]))
        p = np.outer(dy, dx)
        result.append(p.reshape(-1) / p.sum())
    return np.array(result, dtype=np.float32)


@dataclass(frozen=True)
class Geometry:
    start: int
    rows: np.ndarray

    @classmethod
    def measure(cls, request, table, *, left=0):
        page, _ = request.planes
        start = request.ids.index(prompt.IMAGE_ID)
        if request.ids[start : start + page.length] != (prompt.IMAGE_ID,) * page.length:
            raise ValueError("Page patches must form a single run")
        image, boxes = table.render()
        return cls(left + start, weights(image.size, boxes, page.grid))

    def read(self, state):
        span = state[self.start : self.start + self.rows.shape[1]]
        if len(span) != self.rows.shape[1]:
            raise ValueError("Page truncated")
        return torch.as_tensor(self.rows, device=state.device) @ span.float()


class Alphabet:
    """Immutable digit frame, shared by all pages of a restored writer."""

    def __init__(self, head, ids):
        x = head.weight.detach()[list(ids.digits)].double().cpu().numpy()
        self.bases = {n: base(x, n) for n in range(1, inline.N + 1)}

    @torch.no_grad()
    def build(self, states, geometry, mode, *, shift=False):
        if mode not in MODES or (shift and mode != "page"):
            raise ValueError("Invalid page alphabet")
        codes, lost = [], []
        contexts = None
        if mode == "page":
            contexts = (
                torch.cat([g.read(x) for g, x in zip(geometry, states, strict=True)])
                .cpu()
                .numpy()
            )
        pos = 0
        for g in geometry:
            n = len(g.rows)
            z, degenerate = self.bases[n], False
            if contexts is not None:
                z, degenerate = combine(z, contexts[pos : pos + n], shift=shift)
                pos += n
            codes.append(np.pad(z, ((0, inline.N - n), (0, 0))))
            lost.append(degenerate)
        return torch.as_tensor(np.array(codes, np.float32), device=states.device), lost


def enter(states, sequence, codes, ids):
    """Modify only an actual picture position. No mutation of the cached prefix."""
    if sequence.shape != states.shape[:2] or codes.shape != (
        len(states),
        inline.N,
        states.shape[-1],
    ):
        raise ValueError("State and page dimensions disagree")
    book = torch.as_tensor(ids.pictures, device=sequence.device)
    match = sequence[..., None].eq(book)
    i = match.int().argmax(-1)
    z = codes.gather(1, i[..., None].expand(-1, -1, states.shape[-1]))
    x = states.float()
    pictured = x + FEEDBACK * torch.linalg.vector_norm(x, dim=-1, keepdim=True) * z
    return torch.where(match.any(-1, keepdim=True), pictured.to(states.dtype), states)


def redistribute(raw, gate, sizes, offsets, ids):
    """Keep typed marginals and total picture mass exactly (in real arithmetic)."""
    if offsets.shape != (len(raw), inline.N) or sizes.shape != (len(raw),):
        raise ValueError("Expected one pointer offset per output slot")
    z = inline.scores(raw, gate, sizes, "split", ids)
    legal = torch.arange(inline.N, device=raw.device)[None, :] < sizes[:, None]
    d = raw[:, ids.digits].float().masked_fill(~legal, -torch.inf)
    proposed = F.log_softmax(d + offsets.float(), dim=-1)
    total = torch.logsumexp(d, dim=-1) + F.logsigmoid(gate.float())
    z[:, ids.pictures] = proposed + total[:, None]
    return z


class Writer(nn.Module):
    def __init__(self, net, mode, *, ids=None):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.ids = ids or inline.ports()
        self.frame = Alphabet(net.lm_head, self.ids)
        self.update = network.Update(net.model, rank=16)
        width = net.lm_head.weight.shape[1]
        self.switch = inline.Switch(width)
        self.read = nn.Linear(width, 64, bias=False)
        self.send = nn.Linear(64, width, bias=False)
        nn.init.zeros_(self.send.weight)

    def readout(self, head, hidden, sizes, codes):
        ptr = self.send(self.read(hidden.float()))
        offset = torch.bmm(codes, ptr[:, :, None]).squeeze(-1)
        return redistribute(head(hidden), self.switch(hidden), sizes, offset, self.ids)

    @contextmanager
    def active(self, trunk):
        with self.ids.entered(trunk), self.update.apply_to(trunk):
            yield


class Session:
    """The same intervention for a teacher prefix or incremental feedback."""

    def __init__(self, writer, geometry, *, shift=False):
        self.writer, self.geometry, self.shift = writer, geometry, shift
        self.codes = self.fallback = None

    @contextmanager
    def route(self, trunk, sequence):
        def inject(layer, args):
            states = args[0]
            if self.codes is None:
                self.codes, self.fallback = self.writer.frame.build(
                    states, self.geometry, self.writer.mode, shift=self.shift
                )
            return (enter(states, sequence, self.codes, self.writer.ids), *args[1:])

        begin = network.cut_index(trunk, network.BLOCKS)
        handle = trunk.language_model.layers[begin].register_forward_pre_hook(inject)
        try:
            yield
        finally:
            handle.remove()


@torch.inference_mode()
def generate(
    net,
    proc,
    writer,
    jobs,
    *,
    shift=False,
    limit=inline.LIMIT,
    before_feedback=None,
    intervene=None,
):
    """Return free Mixed replies and the per-page rank-loss flags."""
    jobs = list(jobs)
    trunk = net.model
    if not jobs or not 1 <= limit <= inline.LIMIT or trunk.training or writer.training:
        raise ValueError("Use an evaluation model and at least one page")
    writer.ids.check(proc)
    pens = [inline.Pen(table, ids=writer.ids) for _, _, table in jobs]
    queries = [inline.query(proc, q, page) for q, page, _ in jobs]
    args, lengths, _ = prompt.batch(
        trunk, queries, device=net.lm_head.weight.device, pad_left=True
    )
    width = args["input_ids"].shape[1]
    geometry = [
        Geometry.measure(r, t, left=width - L)
        for r, (_, _, t), L in zip(queries, jobs, lengths, strict=True)
    ]
    session = Session(writer, geometry, shift=shift)
    counts = torch.as_tensor(
        [len(p.bank.images) for p in pens], device=args["input_ids"].device
    )
    cache = None
    with writer.active(trunk):
        for t in range(limit):
            with session.route(trunk, args["input_ids"]):
                out = trunk(**args, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            z = (
                writer.readout(
                    net.lm_head, out.last_hidden_state[:, -1], counts, session.codes
                )
                .cpu()
                .numpy()
            )
            values = []
            for i, (p, s) in enumerate(zip(pens, z, strict=True)):
                if p.closed:
                    values.append(prompt.PAD)
                    continue
                code = p.step(
                    s,
                    before_feedback=None
                    if before_feedback is None
                    else lambda j, event, i=i: before_feedback(i, j, event),
                    intervene=None
                    if intervene is None
                    else lambda prefix, menu, i=i: intervene(i, t, prefix, menu),
                )
                values.append(code)
            if all(p.closed for p in pens):
                break
            args = network.next_input(
                args["attention_mask"],
                args["position_ids"],
                torch.as_tensor(values, device=counts.device)[:, None],
            )
            del out
    return [p.finish() for p in pens], session.fallback
