"""Contrast the four possible readings at their first different answer mark."""

import math

import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import network, prompt
from research.visual_dialogue import learn
from . import cases

MODES = ("regular", "fork")
LAMBDA = 0.25
MAJORITY = math.log(5 / 4)


def difficulty(costs):
    """Negative log harmonic mean probability, one per group of four."""
    if costs.ndim != 2 or costs.size(1) != 4 or not len(costs):
        raise ValueError(
            "A row is two requests for the same problem, each in type and print"
        )
    return torch.logsumexp(costs, dim=-1) - math.log(4)


def positions(answers):
    if not answers or len(answers) % 4:
        raise ValueError("Incomplete four-view unit")
    result = []
    offset = 0
    for i in range(0, len(answers), 4):
        a, b, d, e = answers[i : i + 4]
        if a != b or d != e:
            raise ValueError("The target depends on the presentation")
        f = cases.fork(a, d)
        for item in (a, b, d, e):
            result.append(offset + f)
            offset += len(item)
    return result


def measurements(per_action, answers, new):
    """Sum request means so microbatch boundaries do not change the objective."""
    lengths = list(map(len, answers))
    if per_action.shape != (sum(lengths),) or min(lengths) < 1:
        raise ValueError("Inconsistent answer costs")
    w = per_action.new_tensor([1 / len(a) for a in answers for _ in a])
    ordinary = (w * per_action).sum()
    extra = per_action.new_zeros(())
    certified = extra.detach()
    branch_ce = extra.detach()
    if new:
        d = per_action[positions(answers)].reshape(-1, 4)
        diff = difficulty(d)
        extra = diff.sum() * 4
        certified = (diff.detach() < MAJORITY).sum().to(per_action.dtype)
        branch_ce = d.detach().sum()
    return torch.stack(
        (ordinary, extra, certified, branch_ce, per_action.detach().sum())
    )


def action_losses(trunk, states, starts, answers):
    B, T, _ = states.shape
    if B != len(starts) or B != len(answers):
        raise ValueError("Inconsistent training data")
    where = []
    labels = []
    for i, (start, reply) in enumerate(zip(starts, answers, strict=True)):
        if (
            not reply
            or not 1 <= start <= T
            or start + len(reply) - 1 > T
            or reply[-1] != prompt.END
            or any(not 0 <= q < prompt.PAD for q in reply[:-1])
        ):
            raise ValueError("Not a visible path ending with a voluntary close")
        first = i * T + start - 1
        where.extend(range(first, first + len(reply)))
        labels.extend(reply[:-1])
        labels.append(prompt.PAD + 1)
    z = network.projector(trunk, states.flatten(0, 1)[where])
    return F.cross_entropy(
        learn.panel_logits(z).float(),
        torch.tensor(labels, device=z.device),
        reduction="none",
    )


def lr(step, count):
    if not 1 <= step <= count or count <= 64:
        raise ValueError("Bad learning rate schedule")
    if step <= 64:
        return 3e-5 * step / 64
    return 3e-5 * (0.55 + 0.45 * math.cos(math.pi * (step - 64) / (count - 64)))


def update(trunk, delta, opt, batches, arm, *, new, step, count):
    if arm not in MODES:
        raise ValueError(arm)
    rate = lr(step, count)
    opt.param_groups[0]["lr"] = rate
    opt.zero_grad(set_to_none=True)
    summary = torch.zeros(5, device=trunk.device, dtype=torch.float64)
    n = labels = 0
    with delta.apply_to(trunk):
        for x, pos, _, starts, y in batches:
            states = network.complete(trunk, x, pos)
            costs = action_losses(trunk, states, starts, y)
            values = measurements(costs, y, new)
            loss = (
                values[0] + (LAMBDA * values[1] if arm == "fork" else 0.0)
            ) / learn.EFFECTIVE
            loss.backward()
            n += len(y)
            labels += len(costs)
            summary += values.detach().double()
            del states, costs, values, loss, x, pos
    if n != learn.EFFECTIVE:
        raise ValueError("Incomplete optimizer step")
    norm = torch.nn.utils.clip_grad_norm_(
        delta.parameters(), 1, error_if_nonfinite=True
    )
    opt.step()
    v = torch.cat((summary, norm.double().reshape(1))).tolist()
    if not all(math.isfinite(z) for z in v):
        raise ArithmeticError("Nonfinite step")
    return dict(
        step=step,
        new=new,
        lr=rate,
        ce=v[0] / n,
        fork=v[1] / n,
        above_half=int(v[2]),
        at_branch=v[3] / n,
        per_action=v[4] / labels,
        n=n,
        labels=labels,
        norm=v[5],
    )
