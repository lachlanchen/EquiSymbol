"""Compress normalized keys using two residual stages, with a measurable MAP condition."""

from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from radial.stream_packed_brush import PackedBrush, BLOCKS, BOOKS, WORDS, D, DEPTH, FULL, SCALE
from research.stream_writing_draws import stamp

SEED = 841038
STEPS = 30


def labels(x, words):
    # x^2 is constant over all choices. Ties choose the first column.
    return torch.baddbmm(words.square().sum(-1)[:, None], x, words.transpose(1, 2), alpha=-2).argmin(-1)


def at(words, chosen):
    return words.gather(1, chosen[:, :, None].expand(-1, -1, words.size(-1)))


def update(x, old, assign):
    batch, n, dim = x.shape
    key = assign.argsort(dim=1, stable=True)
    v = at(x, key)
    counts = assign.new_zeros((batch, old.size(1))).scatter_add_(1, assign, torch.ones_like(assign))
    means = torch.segment_reduce(v, "mean", lengths=counts, axis=1, unsafe=False)
    return torch.where((counts > 0).unsqueeze(-1), means, old)


@torch.no_grad()
def reduce(net):
    if net.training or net.names.shape[1] != FULL or len(net.names) < WORDS:
        raise ValueError("expected a frozen full table")
    rng = np.random.Generator(np.random.PCG64(SEED))
    x = (
        F.normalize(net.names.detach().float(), dim=1)
        .reshape(-1, BLOCKS, D)
        .transpose(0, 1)
        .contiguous()
    )
    state = []
    groups = []
    records = []
    for i in range(DEPTH):
        key = np.stack([rng.choice(x.size(1), WORDS, replace=False) for _ in range(BLOCKS)])
        old = at(x, torch.from_numpy(key).to(x.device))
        curve = []
        for j in range(STEPS):
            chosen = labels(x, old)
            means = update(x, old, chosen)
            error = (x - at(means, chosen)).square().sum() / x.size(1)
            curve.append(float(error))
            old = means
        final = labels(x, old)
        x = x - at(old, final)
        score = float(x.square().sum() / x.size(1))
        assert all(right <= left + 1e-6 for left, right in zip(curve, curve[1:] + [score]))
        state.append(old)
        groups.append(final.byte())
        records.append(
            dict(
                stage=i,
                initial=stamp(key),
                curve=curve,
                distortion=score,
                used=[len(np.unique(g)) for g in final.cpu().numpy()],
            )
        )
    codes = torch.cat(groups, 0).T.contiguous()
    table = torch.cat(state, 0)
    seen = len(np.unique(codes.cpu().numpy(), axis=0))
    assert codes.shape == (len(net.names), BOOKS) and table.shape == (BOOKS, WORDS, D)
    packed = PackedBrush(net, codes, table)
    x0 = F.normalize(net.names.detach().double(), dim=1)
    x1 = F.normalize(packed.rows(double=True), dim=1)
    delta = (x1 - x0).norm(dim=1)
    n = int(net.names.numel() * net.names.element_size())
    a = int(codes.numel() * codes.element_size())
    b = int(table.numel() * table.element_size())
    return packed, dict(
        rounds=STEPS,
        seed=SEED,
        stages=records,
        distinct_keys=seen,
        shared_keys=len(net.names) - seen,
        address_hash=stamp(codes.cpu().numpy()),
        largest=float(delta.max()),
        mean=float(delta.mean()),
        dense_bytes=n,
        addresses=a,
        atoms=b,
        packed_bytes=a + b,
        table_ratio=n / (a + b),
        dense=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in packed.parameters()),
        counting_choices=sum(p.numel() for p in packed.parameters()) + codes.numel(),
    )


class Stability:
    """Sufficient comparison for a table swap at fixed input activations."""

    def __init__(self, old, new):
        if old.shape != new.shape or old.ndim != 2 or len(old) < 2:
            raise ValueError("bad matrices")
        a = F.normalize(old.detach().double(), dim=1)
        b = F.normalize(new.detach().double(), dim=1)
        self.movement = (a - b).norm(dim=1) * SCALE
        self.max = float(self.movement.max())
        self.a = a
        self.b = b

    def check(self, z):
        x = F.normalize(z.detach().double(), dim=1)
        a = SCALE * F.linear(x, self.a)
        b = SCALE * F.linear(x, self.b)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert not ((a - b).abs() > self.movement + 1e-9).any()
        original = a.argmax(dim=1)
        changed = b.argmax(dim=1)
        # Both tests use only old logits and input-independent movement bounds.
        i = torch.arange(len(x), device=x.device)
        upper = (a + self.movement).scatter_(1, original[:, None], -torch.inf)
        margin = a[i, original] - self.movement[original] - upper.amax(1)
        scores = a.topk(2, dim=1).values
        uniform = scores[:, 0] - scores[:, 1] > 2 * self.max + 1e-9
        guaranteed = margin > 1e-9
        assert (guaranteed | ~uniform).all() and torch.equal(original[guaranteed], changed[guaranteed])
        return original, changed, guaranteed, uniform, margin
