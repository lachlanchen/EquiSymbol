"""Matched spatial heads for selecting a single printed word."""

from __future__ import annotations
from hashlib import sha256
import math
import numpy as np
import torch
import torch.nn.functional as F
from . import (
    regional_learning as learn,
    regional_evidence as e,
    print_location as address,
)

SEED = 1200436


def project(raw, position, valid, shape):
    valid = valid.squeeze(-1).bool()
    odds = raw[:, :, 0].masked_fill(~valid, -torch.inf)
    p = odds.softmax(-1)
    # Position carries twice the normalized cell centre minus one.
    xy = (position[:, :, 1:3] + 1) * 0.5 + (raw[:, :, 1:3].sigmoid() - 0.5) / shape[
        :, None
    ]
    radii = 0.5 * torch.stack(
        (raw[:, :, 3] - 2.0, raw[:, :, 4] - 3.0), -1
    ).sigmoid().clamp_min(0.0001)
    return odds, p, torch.cat((xy - radii, xy + radii), -1).clamp(0.0, 1.0)


def spread(prob, edges):
    """Half the expected pairwise absolute edge distance in O(N log N)."""
    ordered, indices = edges.sort(dim=1, stable=True)
    w = prob.unsqueeze(-1).expand_as(edges).gather(1, indices)
    return (w * (ordered * w.cumsum(1) - (w * ordered).cumsum(1))).sum(1)


def loss(raw, position, valid, shape, box, target, distribution):
    odds, p, v = project(raw, position, valid, shape)
    point = (p.unsqueeze(-1) * (v - box[:, None]).abs()).sum(1)
    penalty = point - spread(p, v) if distribution else point
    return (
        F.cross_entropy(odds, target, reduction="none") * 0.25
        + 4.0 * (penalty[:, 0] + penalty[:, 2])
        + 8.0 * (penalty[:, 1] + penalty[:, 3])
    )


def labels(rows, dev):
    shapes = np.array([v["grid"][::-1] for v in rows])
    sizes = np.array([v["size"] for v in rows])
    rectangles = np.array([v["box"] for v in rows])
    start, end = rectangles[:, :2], rectangles[:, 2:]
    if not np.all((0 <= start) & (start < end) & (end <= sizes)):
        raise ValueError("Invalid box")
    x, y = (((start + end) * shapes) // (2 * sizes)).T
    index = y * shapes[:, 0] + x
    coords = rectangles / np.tile(sizes, 2)
    return tuple(
        torch.as_tensor(v, device=dev)
        for v in (
            shapes.astype("float32"),
            coords.astype("float32"),
            index.astype("int64"),
        )
    )


def train(data, task, mode, progress, epochs=14):
    if mode not in (*address.RULES, "patch"):
        raise ValueError("Unknown rule")
    torch.manual_seed(SEED)
    dev = data.signal.device
    n = len(data.signal)
    net = e.Field(True) if mode == "patch" else address.network()
    init = sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    net = net.to(dev)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=0.0015,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=dev.type == "cuda",
    )
    weights = data.weights(True) if mode == "patch" else None
    rng = np.random.default_rng(SEED)
    batch = learn.BATCH
    steps = math.ceil(n / batch)
    schedule = sha256()
    keep = (torch.arange(steps * batch, device=dev) < n).view(steps, batch)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(n)
        schedule.update(order.astype("<i8").tobytes())
        indices = torch.tensor(np.resize(order, steps * batch), device=dev).view(
            steps, batch
        )
        report = torch.empty(steps, 2, device=dev)
        for j, (ix, active) in enumerate(zip(indices, keep, strict=True)):
            done = epoch * steps + j + 1
            lr = learn.rate(done, steps * epochs)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            parts = data.inputs(ix)
            raw = net(*parts)
            if weights is not None:
                vector = learn.objective(raw, weights.index_select(0, ix))
            else:
                dims, box, centre = (v.index_select(0, ix) for v in task)
                vector = loss(
                    raw, parts[1], parts[2], dims, box, centre, mode == "distribution"
                )
            mass = (vector * active).sum()
            (mass / active.sum()).backward()
            report[j, 0] = mass.detach()
            report[j, 1] = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        measured = report.cpu().numpy()
        if not np.isfinite(measured).all():
            raise ArithmeticError("Divergence")
        item = dict(
            epoch=epoch + 1,
            updates=done,
            lr=lr,
            loss=float(measured[:, 0].sum(dtype=float) / n),
            max_grad=float(measured[:, 1].max()),
            clipped=int((measured[:, 1] > 1).sum()),
        )
        history.append(item)
        if progress:
            progress(mode, item)
    return net.eval().cpu(), dict(
        initial=init,
        order=schedule.hexdigest(),
        epochs=history,
        parameters=sum(p.numel() for p in net.parameters()),
        updates=done,
    )
