"""One digit per returned row, with a conditional change of visual unit."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from equisymbol.visual_dialogue import network as n, letterpress as m, library
from research.visual_library import learn as base
from research.inline_glyphs.learn import rate
from research.visual_dialogue import common as c
from .choose import SEED

BATCH = 16
STEPS = 1536


def schedule(turns, steps=STEPS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    bins = []
    for p in ("sign", "word"):
        for second in (False, True):
            indices = [
                i
                for i, item in enumerate(turns)
                if item["pool"] == p and item["second"] == second
            ]
            assert len(indices) == 4 * steps
            rng.shuffle(indices)
            bins.append(indices)
    match = [
        [j for group in bins for j in group[i : i + 4]] for i in range(0, 4 * steps, 4)
    ]
    plan = [list(base.batches(indices, turns)) for indices in match]
    assert sorted(i for s in plan for group in s for i in group) == list(
        range(len(turns))
    )
    return plan, dict(
        **base.summary(turns, plan),
        assignments=c.digest(c.orjson.dumps(match)),
        labels=sum(len(r["y"]) for r in turns),
        choices=sum(sum(f >= 0 for f in r["flags"]) for r in turns),
    )


def initialize(trunk, previous, steps, *, blocks=n.BLOCKS, rank=n.RANK):
    torch.manual_seed(SEED)
    net = m.Writer(trunk, blocks=blocks, rank=rank)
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


def loss(trunk, net, state, lengths, rows, digits):
    idx, weights, valid, addresses, units = ([] for _ in range(5))
    for i, (length, row) in enumerate(zip(lengths, rows, strict=True)):
        y = row["y"]
        start = i * state.size(1) + length - 1
        a = [digits.index(t) for t in y]
        flags = row["flags"]
        if (
            not 0 < length <= state.size(1) - len(y) + 1
            or not 1 <= row["count"] <= 9
            or not y
            or len(a) != len(flags)
            or flags[-1] != -1
            or a[-1] != 0
            or 0 in a[:-1]
            or max(a) > row["count"]
            or any(f not in (-1, 0, 1) for f in flags)
        ):
            raise ValueError("Unrepresentable action sequence")
        idx.extend(range(start, start + len(a)))
        weights.extend([1 / len(y)] * len(y))
        valid.extend([row["count"]] * len(y))
        addresses.extend(a)
        units.extend(flags)

    def vector(xs):
        return torch.as_tensor(xs, device=state.device)

    h = state.flatten(0, 1)[vector(idx)]
    z = library.score(trunk, vector(digits), h)
    mask = torch.arange(len(digits), device=h.device).unsqueeze(0) > vector(
        valid
    ).unsqueeze(1)
    z = z.masked_fill(mask, -torch.inf)
    y = vector(addresses)
    f = vector(units)
    g = net.switch(h)
    row_cost = F.cross_entropy(z, y, reduction="none")
    gate_cost = F.binary_cross_entropy_with_logits(
        g, f.clamp_min(0).float(), reduction="none"
    ) * (f >= 0)
    cost = row_cost + gate_cost
    joint = (cost * vector(weights)).sum()
    row_hit = z.argmax(-1) == y
    unit_hit = ((g > 0) == (f == 1)) | (f < 0)
    stats = torch.stack(
        [
            joint.detach(),
            row_cost.detach().sum(),
            gate_cost.detach().sum(),
            (row_hit & unit_hit).sum(),
            row_hit.sum(),
            (unit_hit & (f >= 0)).sum(),
            (f >= 0).sum(),
        ]
    )
    return joint, stats.double()


def update(trunk, net, op, cache, groups, i, *, blocks=n.BLOCKS):
    speed = rate(i, STEPS)
    for mult, group in enumerate(op.param_groups, 1):
        group["lr"] = mult * speed
    op.zero_grad(set_to_none=True)
    sums = torch.zeros(7, device=trunk.device, dtype=torch.float64)
    labels = total = 0
    with net.active(trunk):
        for g in groups:
            rows, payload, lengths = base.get(trunk, cache, g)
            state = n.encode(trunk, payload, blocks=blocks)
            hidden = n.complete(trunk, state, payload["position_ids"], blocks=blocks)
            amount, stats = loss(trunk, net, hidden, lengths, rows, cache.digits)
            (amount / BATCH).backward()
            sums += stats
            total += len(rows)
            labels += sum(len(r["y"]) for r in rows)
            del amount, stats, hidden, state, payload
    assert total == BATCH
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    values = torch.cat([sums, norm.reshape(1)]).tolist()
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite weights or costs")
    avg, address, gate, a, b, cells, tags, grad = values
    return dict(
        step=i,
        lr=speed,
        ce=avg / BATCH,
        address=address / labels,
        unit=gate / max(tags, 1),
        labels=labels,
        choices=int(tags),
        correct=int(a),
        rows=int(b),
        units=int(cells),
        norm=grad,
    )


def audit(log, plan, turns):
    for i, (row, step) in enumerate(zip(log, plan, strict=True), 1):
        data = [turns[k] for g in step for k in g]
        assert row["step"] == i and row["lr"] == rate(i, STEPS)
        assert row["labels"] == sum(len(r["y"]) for r in data)
        assert row["choices"] == sum(sum(f >= 0 for f in r["flags"]) for r in data)
        assert (
            0 <= row["correct"] <= row["rows"] <= row["labels"]
            and 0 <= row["units"] <= row["choices"] <= row["labels"]
        )
        assert all(math.isfinite(v) and v >= 0 for v in row.values())
