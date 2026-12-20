"""One ordered, input-only schedule for both normalization laws."""

from __future__ import annotations
from collections import defaultdict
import math

import numpy as np
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import inline as m, network as n, prompt
from research.visual_library import learn as original

SEED = 1200362
BATCH = 16
WARM = 32
RATE = 8e-5
WIDTH = 4096
MAX_LABELS = 192


def order(turns):
    rng = np.random.Generator(np.random.PCG64(SEED))
    pools = defaultdict(list)
    for i, r in enumerate(turns):
        if not 0 <= r["j"] < 4 or r["pool"] not in ("sign", "word"):
            raise ValueError("Missing request type")
        pools[r["pool"], r["j"]].append(i)
    if len(pools) != 8 or len(turns) % BATCH:
        raise ValueError("Inexact training schedule")
    for p in pools.values():
        if len(p) * 8 != len(turns):
            raise ValueError("Unbalanced requests")
        rng.shuffle(p)
    steps = []
    for i in range(0, len(turns) // 8, 2):
        indices = [j for key in sorted(pools) for j in pools[key][i : i + 2]]
        steps.append(batches(indices, turns))
    assert sorted(k for step in steps for g in step for k in g) == list(
        range(len(turns))
    )
    return steps


def batches(indices, turns):
    groups = []
    group = []
    mass = 0
    for i in sorted(indices, key=lambda k: -original.size(turns[k])):
        labels = len(turns[i]["y"])
        if labels > MAX_LABELS or original.size(turns[i]) > WIDTH:
            raise ValueError("Question exceeds training window")
        if group and (
            original.size(turns[group[0]]) * (len(group) + 1) > WIDTH
            or mass + labels > MAX_LABELS
        ):
            groups.append(group)
            group = []
            mass = 0
        group.append(i)
        mass += labels
    if group:
        groups.append(group)
    return groups


def rate(i, steps):
    if steps <= WARM or not 1 <= i <= steps:
        raise ValueError("Outside training schedule")
    if i <= WARM:
        return RATE * i / WARM
    return RATE * (0.55 + 0.45 * math.cos(math.pi * (i - WARM) / (steps - WARM)))


def initialize(trunk, arm, previous, steps, *, blocks=n.BLOCKS, rank=n.RANK):
    torch.manual_seed(SEED)
    net = m.Writer(trunk, arm, blocks=blocks, rank=rank)
    net.update.load_state_dict(previous, strict=True)
    net.to(trunk.device)
    # A smaller step for the inherited branch. Both laws use the same two groups.
    op = torch.optim.AdamW(
        [
            dict(params=net.update.parameters(), lr=rate(1, steps)),
            dict(params=net.switch.parameters(), lr=2 * rate(1, steps)),
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=trunk.device.type == "cuda",
    )
    return net, op


def loss(trunk, net, state, lengths, rows):
    positions = []
    sizes = []
    labels = []
    scales = []
    for i, (r, q) in enumerate(zip(rows, lengths, strict=True)):
        y = r["y"]
        count = r["count"]
        if (
            q <= 0
            or not 1 <= len(y) <= m.LIMIT
            or q + len(y) - 1 > state.shape[1]
            or y[-1] != prompt.END
            or not 1 <= count <= 9
        ):
            raise ValueError("Invalid teacher forcing")
        absent = set(net.ids.unused) - set(net.ids.pictures[:count])
        if any(not 0 <= k < prompt.PAD or k in absent for k in y[:-1]):
            raise ValueError("Target is not legal on this page")
        first = i * state.shape[1] + q - 1
        positions.extend(range(first, first + len(y)))
        sizes.extend([count] * len(y))
        labels.extend(y)
        scales.extend([1 / len(y)] * len(y))
    if len(positions) > MAX_LABELS or len(rows) != len(state):
        raise ValueError("Shape outside envelope")

    def as_tensor(xs):
        return torch.as_tensor(xs, device=state.device)

    h = state.flatten(0, 1)[as_tensor(positions)]
    logits = net.readout(trunk, h, as_tensor(sizes))
    y = as_tensor(labels)
    term = F.cross_entropy(logits, y, reduction="none")
    raw = term.detach()
    pic = (y[:, None] == as_tensor(net.ids.pictures)).any(-1)
    hit = logits.detach().argmax(-1) == y
    ce = (term * as_tensor(scales)).sum()
    # No per-token synchronizations.
    stats = torch.stack(
        (
            ce.detach(),
            raw.sum(),
            (raw * pic).sum(),
            hit.sum(),
            (hit & pic).sum(),
            pic.sum(),
        )
    ).double()
    return ce, stats


def update(trunk, net, op, cache, groups, i, steps, *, blocks=n.BLOCKS):
    speed = rate(i, steps)
    for rate_factor, group in enumerate(op.param_groups, 1):
        group["lr"] = rate_factor * speed
    op.zero_grad(set_to_none=True)
    sums = torch.zeros(6, device=trunk.device, dtype=torch.float64)
    labels = 0
    requests = 0
    with net.active(trunk):
        for g in groups:
            rows, payload, lengths = original.get(trunk, cache, g)
            state = n.encode(trunk, payload, blocks=blocks)
            hidden = n.complete(trunk, state, payload["position_ids"], blocks=blocks)
            ce, stats = loss(trunk, net, hidden, lengths, rows)
            (ce / BATCH).backward()
            sums += stats
            requests += len(rows)
            labels += sum(len(r["y"]) for r in rows)
            del state, hidden, ce, stats, payload, rows
    if requests != BATCH:
        raise ValueError("Incomplete update")
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    values = torch.cat((sums, norm.reshape(1))).tolist()
    if not all(map(math.isfinite, values)):
        raise ArithmeticError("Unstable update")
    avg, raw, pc, correct, copied, photos, grad = values
    return dict(
        step=i,
        lr=speed,
        ce=avg / BATCH,
        token_nats=raw / labels,
        photo_nats=pc / photos,
        labels=labels,
        photos=int(photos),
        correct=int(correct),
        photo_correct=int(copied),
        norm=grad,
    )
