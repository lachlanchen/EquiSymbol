"""Contiguous address ranges, reversible image observations and page-level holdout."""

from math import cos, pi
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from equisymbol.document_eye import full_vision as v, runtime
from . import study as h
from .study import z

PASSES = 6
COUNT = 32
RATE = 0.0015
Q = v.D + v.DETAIL
# 480 signed bytes, 2 scales, 12 location features, class and presence
BYTES = Q + 64


def reader(reservation, device="cuda"):
    pkg = z.read("package", reservation["package"])
    return runtime.Reader.load(
        folder=z.W, pin=pkg["files"][runtime.NAME], device=device
    )


def physical(attributes, size):
    xy = attributes[:, :2] * np.asarray(size, dtype=np.float32)
    span = np.exp(attributes[:, 2:4]) * 16
    boxes = np.column_stack((xy, span))
    assert np.isfinite(boxes).all() and (span >= 1).all()
    return boxes


def arrange(entries):
    groups = []
    offset = 0
    for r in entries:
        count = r["seen"]
        m = (count + v.PIECE - 1) // v.PIECE
        assert 0 < count <= 8192 and isinstance(r["cal"], bool)
        groups.append([offset, m, count, int(r["cal"])])
        offset += m
    return np.asarray(groups, dtype="<i4")


def indices(addresses):
    fit = []
    cal = []
    pos = 0
    for offset, count, n, hold in addresses.tolist():
        assert (
            offset == pos and hold in (0, 1) and count == (n + v.PIECE - 1) // v.PIECE
        )
        (cal if hold else fit).extend(range(offset, offset + count))
        pos += count
    assert len(fit) + len(cal) == pos
    return np.array(fit, dtype=np.int64), np.array(cal, dtype=np.int64)


def pack(low, high, geometry, labels):
    n = len(low)
    if not (
        0 < n <= 8192
        and low.shape == (n, v.D)
        and high.shape == (n, v.DETAIL)
        and geometry.shape == (n, 12)
        and labels.shape == (n,)
    ):
        raise ValueError("Incorrect aligned marks")
    a, u = v.quantize(low)
    b, w = v.quantize(high)
    aux = (
        torch.cat(
            (u, w, geometry.float(), labels[:, None].float(), torch.ones_like(u)),
            dim=-1,
        )
        .contiguous()
        .view(torch.int8)
    )
    out = torch.cat((a, b, aux), dim=1)
    return F.pad(out, (0, 0, 0, (-n) % v.PIECE)).view(-1, v.PIECE, BYTES)


def unpack(x):
    if x.ndim != 3 or x.dtype != torch.int8 or x.shape[1:] != (v.PIECE, BYTES):
        raise ValueError("Wrong storage layout")
    data = x[..., Q:].view(torch.float32)
    first = v.restore(x[..., : v.D], data[..., 0:1])
    second = v.restore(x[..., v.D : Q], data[..., 1:2])
    return (
        torch.cat((first, second, data[..., 2:14]), dim=-1),
        data[..., 14].long(),
        data[..., 15] > 0,
    )


def rate(step, total):
    warm = max(1, round(0.05 * total))
    if step <= warm:
        return RATE * step / warm
    return RATE * (0.05 + 0.475 * (1 + cos(pi * (step - warm) / (total - warm))))


def open_bank(d, device="cuda"):
    # Sequential bounded transfer keeps old memory mappings reclaimable.
    path = h.file(d, h.FEATURES)
    addresses = np.load(h.file(d, h.ARCHIVE), allow_pickle=False)
    fit, cal = indices(addresses)
    shape = (len(fit) + len(cal), v.PIECE, BYTES)
    assert path.stat().st_size == int(np.prod(shape)) == d["bytes"]
    assert len(fit) and len(cal) and len(fit) == d["course"]["train"]["pieces"]
    x = torch.empty(shape, dtype=torch.int8, device=device)
    with Path(path).open("rb", buffering=0) as stream:
        for part in x.split(768):
            block = np.empty(part.shape, dtype=np.int8)
            assert stream.readinto(block) == block.nbytes
            part.copy_(torch.from_numpy(block))
        assert stream.read(1) == b""
    return x, fit, cal


def plan(fit, seed=h.SEED, passes=PASSES):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(fit) for _ in range(passes)]).astype("<i8")


def spectral(learner, batch, mask, amp=True):
    views, target, valid = batch
    hidden = mask & valid
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        q, a = learner(views, valid, hidden)
    logits = learner.logits(q.flatten(0, 1))
    take = valid & ~hidden & (target >= 0)
    labels = target.masked_fill(~take, -100).flatten()
    ce = F.cross_entropy(logits, labels, reduction="sum") / take.sum().clamp_min(1)
    clean = F.normalize(views[..., : v.D].detach(), dim=-1)
    penalty = ((1 - (a * clean).sum(-1)) * hidden).sum() / hidden.sum().clamp_min(1)
    use = learner.kind in ("predict", "code")
    loss = ce + (0.5 if use else 0) * penalty
    with torch.no_grad():
        correct = (logits.argmax(dim=-1) == labels).sum()
        stats = torch.stack(
            (
                loss.detach(),
                ce.detach(),
                penalty.detach(),
                correct,
                take.sum(),
                hidden.sum(),
                valid.sum(),
                (valid & (target >= 0)).sum(),
            )
        )
    return loss, stats
