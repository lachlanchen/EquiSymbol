"""Fit the five predeclared spatial responses on the same optical recordings."""

from __future__ import annotations
from dataclasses import dataclass
from math import pi, cos
from hashlib import sha256
import numpy as np
import torch
import torch.nn.functional as F
from . import answer_region as r

SEED = 1200425
BATCH = 32
EPOCHS = 10


def topology(hw, slots):
    """3 by 3, including the site itself. A sentinel represents missing edges."""
    h, w = hw
    n = h * w
    arr = np.arange(n).reshape(h, w)
    box = np.pad(arr, 1, constant_values=slots)
    near = np.full((slots, 9), slots, dtype=np.int64)
    near[:n] = np.column_stack(
        [box[i : i + h, j : j + w].ravel() for i in range(3) for j in range(3)]
    )
    return near


def difference(z, near):
    # z is one scalar projection per site. This is equivalent to subtracting
    # neighbourhood averages separately in every channel before projection.
    index = near.flatten(1)
    values = F.pad(z, (0, 1)).gather(1, index).view_as(near)
    avg = values.sum(-1) / (near != z.shape[1]).sum(-1).clamp_min(1)
    return z - avg


@dataclass
class Batch:
    signal: torch.Tensor
    geometry: torch.Tensor
    valid: torch.Tensor
    near: torch.Tensor
    truth: torch.Tensor
    local: torch.Tensor

    def pick(self, indices):
        return Batch(*(x.index_select(0, indices) for x in vars(self).values()))

    @classmethod
    def collect(cls, rows, device, *, slots=r.BUDGET):
        n = len(rows)
        if n == 0:
            raise ValueError("Empty training corpus")
        signal = torch.empty((n, 2, slots, r.HEADS), device=device, dtype=torch.float16)
        # Small auxiliary arrays live on CPU until the full corpus is read.
        geometry = np.zeros((n, slots, 5), np.float32)
        valid = np.zeros((n, slots), bool)
        near = np.zeros((n, slots, 9), np.int64)
        targets = np.zeros((n, slots), np.float32)
        local = np.zeros_like(targets)
        for i, (x, y) in enumerate(rows):
            h, w = y.shape
            m = h * w
            if (
                not 1 <= m <= slots
                or not np.isfinite(y).all()
                or np.any(y < 0)
                or np.any(y > 1)
                or x.dtype != np.float16
                or x.shape != (2, m, r.HEADS)
            ):
                raise ValueError("Damaged observation or occupancy")
            # The observation may be a read-only slice of a large mmap.
            signal[i, :, :m].copy_(torch.from_numpy(np.array(x, copy=True, order="C")))
            signal[i, :, m:] = 0
            near[i] = topology((h, w), slots)
            geometry[i, :m] = r.position((h, w)).reshape(m, 5)
            valid[i, :m] = True
            targets[i, :m] = y.ravel()
            local[i, :m] = r.GAIN * r.coupling(2.0 * y - 1.0).ravel()
        return cls(
            signal,
            *(
                torch.as_tensor(v, device=device)
                for v in (geometry, valid, near, targets, local)
            ),
        )

    def normalize(self):
        """Population moments for u, v and v minus u across unpadded cells."""
        accum = torch.zeros(
            (2, 3, r.HEADS), device=self.signal.device, dtype=torch.float64
        )
        for group in self.signal.split(16):
            a, b = group.double().unbind(1)
            for j, z in enumerate([a, b, b - a]):
                accum[0, j] += z.sum((0, 1))
                accum[1, j] += z.square().sum((0, 1))
        mean, meansq = (accum / self.valid.sum()).unbind()
        sd = (meansq - mean.square()).clamp_min(1.0e-6).sqrt()
        if not torch.isfinite(sd).all():
            raise ArithmeticError("Nonfinite conditioning signal")
        return mean, sd


def unfold(coeff, arm, moments):
    """Change of coordinates for serving. Constants in the local difference cancel."""
    if arm == "position":
        return coeff
    mean, sd = moments
    a, b = coeff[5:].reshape(2, -1)
    j = 1 if arm == "after" else 0
    surround = arm in ("before", "after")
    a = a / sd[j]
    bias = coeff[:1] - a @ mean[j]
    k = j if surround else 2
    b = b / sd[k]
    if not surround:
        bias = bias - b @ mean[k]
    return torch.cat((bias, coeff[1:5], a, b))


def local_field(coeff, arm, batch, uv, moments):
    z = unfold(coeff, arm, moments)
    b = batch.geometry @ z[:5]
    if arm == "position":
        return b
    a, k = z[5:].view(2, r.HEADS)
    u, v = uv
    if arm in ("before", "after"):
        x = v if arm == "after" else u
        return b + x @ a + difference(x @ k, batch.near)
    return b + u @ a + (v - u) @ k


def losses(params, batch, moments):
    uv = batch.signal.float().unbind(1)
    valid = batch.valid
    totals = valid.sum(-1)

    def loss(arm):
        score = local_field(params[arm], arm, batch, uv, moments)
        if arm != "independent":
            score = score + batch.local
        cells = F.binary_cross_entropy_with_logits(score, batch.truth, reduction="none")
        return ((cells * valid).sum(-1) / totals).mean()

    return torch.stack([loss(a) for a in r.ARMS])


def rate(i, n):
    return 0.0001 + 0.00095 * (1 + cos(pi * i / (n - 1)))


def train(batch, report=None):
    """Ten common permutations. One independent AdamW state and cap per estimator."""
    dev = batch.signal.device
    n = len(batch.signal)
    moments = batch.normalize()
    m32 = tuple(x.float() for x in moments)
    generator = np.random.Generator(np.random.PCG64(SEED))
    params = {
        a: torch.nn.Parameter(torch.zeros(r.length(a), device=dev, dtype=torch.float32))
        for a in r.ARMS
    }
    opt = torch.optim.AdamW(
        list(params.values()),
        lr=0.002,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    history = []
    total = EPOCHS * ((n + BATCH - 1) // BATCH)
    updates = 0
    for epoch in range(EPOCHS):
        order = generator.permutation(n)
        rows = torch.as_tensor(order, device=dev)
        values = torch.zeros(len(params), device=dev, dtype=torch.float64)
        peak = torch.zeros_like(values)
        for chunk in rows.split(BATCH):
            opt.param_groups[0]["lr"] = rate(updates, total)
            opt.zero_grad(set_to_none=True)
            cost = losses(params, batch.pick(chunk), m32)
            cost.sum().backward()
            norm = torch.stack(
                [
                    torch.nn.utils.clip_grad_norm_([v], 1.0, foreach=False)
                    for v in params.values()
                ]
            )
            opt.step()
            values += cost.detach() * len(chunk)
            peak = torch.maximum(peak, norm)
            updates += 1
        if not (torch.isfinite(peak).all() and torch.isfinite(values).all()):
            raise ArithmeticError("Nonfinite fit")
        rec = dict(
            epoch=epoch + 1,
            updates=updates,
            rows=n,
            rate=opt.param_groups[0]["lr"],
            permutation=sha256(order.astype("<i8").tobytes()).hexdigest(),
            loss=dict(zip(r.ARMS, (values / n).tolist())),
            max_gradient=dict(zip(r.ARMS, peak.tolist())),
        )
        history.append(rec)
        if report is not None:
            report(rec)
    if total != updates:
        raise RuntimeError("Incorrect number of updates")
    coeff = {
        arm: r.unpack(unfold(p.detach().double(), arm, moments).cpu().numpy(), arm)
        for arm, p in params.items()
    }
    return coeff, history
