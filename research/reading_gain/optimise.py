"""Training and first-step checks on the exact visual curriculum."""

import math
import torch
from equisymbol.visual_dialogue import network as n, reading_gain as g
from research.visual_dialogue import blocks, learn
from research.ink_prediction import bank, learner as l

PEAK = 0.001


def rate(number):
    return learn.rate(number) * (PEAK / 0.000075)


def fresh(device):
    delta = g.Gain().to(device)
    if sum(v.numel() for v in delta.parameters()) != g.COUNT:
        raise RuntimeError("Wrong number of fitted coefficients")
    op = torch.optim.AdamW(
        delta.parameters(),
        lr=rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    return delta, op


def check_updates(rows, seq, turns):
    for i, r in enumerate(rows, 1):
        if r["lr"] != rate(i) or r["multiplier"] != PEAK / 0.000075:
            raise ArithmeticError("Gain optimisation used a different rate")
        if (
            r["step"] != i
            or r["norm"] < 0
            or not all(math.isfinite(t) for t in r.values())
        ):
            raise ValueError("Step or norm mismatch")
        if r["labels"] != sum(
            len(turns[j]["y"]) for group in seq[i - 1] for j in group
        ):
            raise ValueError("Not all positions were used")
        if not (
            0 <= r["certified"] <= r["correct"] <= r["labels"]
            and r["contradicted"] == 0
        ):
            raise ArithmeticError("Invalid count")
        distances = [0.0, r["one"], r["two"], r["four"], r["complete"], 1.0]
        if (
            any(a > b + 1e-10 for a, b in zip(distances, distances[1:]))
            or not 0.6 * r["labels"] - 1e-9 <= r["mass"] <= r["labels"] + 1e-9
        ):
            raise ArithmeticError("Inconsistent visible prefixes")
    if not (
        len(rows) == len(seq) == learn.STEPS
        and sum(t["labels"] for t in rows) == 589192
    ):
        raise ValueError("Incomplete course")


def first(spec, turns, device):
    seq, stats = l.order(turns)
    assert stats == spec["order"]
    with blocks.reader(
        bank.CACHE / blocks.file(0), spec["blocks"][0]["block"], 0, seq[: blocks.STRIDE]
    ) as fd:
        for j, ids in enumerate(seq[0]):
            yield bank.load(fd, turns, 0, j, ids, device)


def credit(net, layers, stream, levels):
    head = l.classifier(net)
    total = torch.zeros(len(l.NAMES), device=head.weight.device, dtype=torch.float64)
    rows = sites = 0
    with layers:
        for x, pos, teacher, starts, labels in stream:
            states = n.complete(net.model, x, pos)
            top, y, w = l.select(states, starts, labels)
            dx, m = l.backproject(head, top, teacher, y, w, levels)
            top.backward(dx)
            rows += len(starts)
            sites += len(top)
            total += m
            del x, pos, teacher, states, top, dx, m
    if rows != learn.EFFECTIVE:
        raise ValueError("Incomplete update")
    return rows, sites, total


def update(op, delta, number, observed):
    rows, sites, total = observed
    lr = rate(number)
    op.param_groups[0]["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    values = torch.cat([total, norm.detach().double().reshape(1)]).tolist()
    if not all(math.isfinite(x) for x in values) or values[7]:
        raise ArithmeticError("Invalid loss or gradient")
    scores = dict(zip(l.NAMES, values[:-1], strict=True))
    for key in ("ce", "one", "two", "four", "complete"):
        scores[key] /= rows
    return dict(
        step=number,
        labels=sites,
        lr=lr,
        multiplier=PEAK / 0.000075,
        norm=values[-1],
        **scores,
    )


def step(net, delta, op, stream, levels, number):
    op.zero_grad(set_to_none=True)
    observed = credit(net, delta.apply_to(net.model), stream, levels)
    return update(op, delta, number, observed)
