"""A change in the requested order must interact with the order of the pictures."""

import math
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import network
from research.visual_dialogue import learn
from research.parallel_reading.loss import action_losses, lr

MODES = ("regular", "fork")
WHICH = 0.12
SMOOTH = 0.04


def contrast(x):
    if x.ndim != 2 or x.shape[0] != 4:
        raise ValueError("Pass 00, 01, 10, 11 as a complete group")
    return ((x[0] - x[1]) + (x[3] - x[2])) * 0.5


def interaction(h, teacher):
    if teacher.shape != h.shape:
        raise ValueError("Incompatible page targets")
    t = F.normalize(teacher.detach().float(), dim=-1)
    u = F.normalize(h.float(), dim=-1)
    direction = t[0] - t[1]
    delta = contrast(u)
    magnitude = direction.square().sum()
    distance = (delta - direction).square().sum()
    return torch.stack(
        (
            distance / (SMOOTH + magnitude),
            magnitude,
            delta.square().sum(),
            (direction * delta).sum(),
        )
    )


def prompt_vectors(hidden, starts):
    if len(hidden) != len(starts) or not all(0 < i <= hidden.shape[1] for i in starts):
        raise ValueError("No state immediately before an answer")
    return hidden[
        torch.arange(len(hidden), device=hidden.device), [i - 1 for i in starts]
    ]


def values(trunk, h, starts, labels, teacher, new):
    costs = action_losses(trunk, h, starts, labels)
    ce = sum(v.mean() for v in torch.split(costs, [len(x) for x in labels]))
    if new:
        measure = interaction(prompt_vectors(h, starts), teacher)
    else:
        measure = h.new_zeros((4,), dtype=torch.float32)
    fields = torch.cat(
        (ce.reshape(1), measure * len(h), costs.detach().sum().reshape(1))
    )
    return fields, len(costs)


def update(trunk, delta, opt, batches, arm, *, new, step, count):
    if arm not in MODES:
        raise ValueError(arm)
    rate = lr(step, count)
    opt.param_groups[0]["lr"] = rate
    opt.zero_grad(set_to_none=True)
    totals = torch.zeros(6, dtype=torch.float64, device=trunk.device)
    n = actions = 0
    with delta.apply_to(trunk):
        for x, pos, teacher, starts, y in batches:
            hidden = network.complete(trunk, x, pos)
            fields, size = values(trunk, hidden, starts, y, teacher, new)
            loss = (
                fields[0] + (WHICH * fields[1] if arm == "fork" else 0)
            ) / learn.EFFECTIVE
            loss.backward()
            totals += fields.detach().double()
            actions += size
            n += len(starts)
            del hidden, fields, loss, x, pos, teacher
    if n != learn.EFFECTIVE:
        raise ValueError("Incomplete update")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1, error_if_nonfinite=True
    )
    opt.step()
    data = torch.cat((totals, norm.double().view(1))).tolist()
    if not all(map(math.isfinite, data)):
        raise ArithmeticError("Nonfinite update")
    return dict(
        step=step,
        new=new,
        lr=rate,
        ce=data[0] / n,
        interaction=data[1] / n,
        target_norm2=data[2] / n,
        prediction_norm2=data[3] / n,
        dot=data[4] / n,
        per_action=data[5] / actions,
        n=n,
        labels=actions,
        norm=data[6],
    )
