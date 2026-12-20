"""Learning which page and which request must supply the first answer."""

from __future__ import annotations
import math

import torch
import torch.nn.functional as F
from equisymbol.visual_dialogue import network as net, prompt
from research.follow_ink.learning import rate
from .study import SEED, FITS
from .messages import CROSS


def create(trunk):
    torch.manual_seed(SEED)
    model = net.Update(trunk, rank=8).to(trunk.device)
    model.train()
    op = torch.optim.AdamW(
        model.parameters(),
        lr=2.0e-4,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=trunk.device.type == "cuda",
    )
    return model, op


def standard(x):
    unit = F.normalize(x, dim=-1, eps=1e-6)
    return F.normalize(unit - unit.mean(0, keepdim=True), dim=-1, eps=1e-6)


def paired(h):
    if h.ndim != 2 or h.shape[0] != 8:
        raise ValueError("Need the eight hidden states in display order")
    # In physical display BA the direction reverses for each positive pair.
    a, b = standard(h[:4]), standard(h[list(CROSS)])
    mats = torch.cat([a @ b.detach().T, b @ a.detach().T], 0) / 0.10
    target = torch.arange(4, device=h.device).repeat(2)
    return F.cross_entropy(mats, target), (mats.argmax(1) == target).float().mean()


def direction(h):
    leaf = h.detach().requires_grad_(True)
    loss, _ = paired(leaf)
    return torch.autograd.grad(0.1 * loss, leaf)[0]


def first(states, rows):
    i = torch.arange(len(rows), device=states.device)
    at = torch.tensor(
        [len(r["student"]["ids"]) - 1 for r in rows], device=states.device
    )
    return states[i, at].float()


def speaking(trunk, states, rows):
    width = states.shape[1]
    ids, labels, weight = [], [], []
    for i, r in enumerate(rows):
        start = len(r["student"]["ids"]) - 1
        y = r["y"]
        if (
            start < 0
            or start + len(y) > width
            or len(y) < 2
            or y[-1] != prompt.END
            or max(y[:-1]) >= prompt.PAD
        ):
            raise ValueError("Wrong target or extent")
        ids.extend(range(i * width + start, i * width + start + len(y)))
        labels.extend(y)
        weight.extend([1.0 / len(y)] * len(y))
    sub = states.flatten(0, 1)[torch.tensor(ids, device=states.device)]
    logits = net.projector(trunk, sub).float()
    ce = F.cross_entropy(
        logits, torch.tensor(labels, device=states.device), reduction="none"
    )
    return torch.stack((ce @ ce.new_tensor(weight), ce.sum()))


def gradient(trunk, model, blocks, match):
    """Preserve the stopped teacher derivative with memory for only two views.

    The backbone and every stochastic layer remain fixed between the two visits.
    CE and the hidden-state derivative enter the same reverse pass.
    """
    if [r["view"] for rs, *_ in blocks for r in rs] != list(range(8)) or len(
        {(r["key"], r["lang"]) for rs, *_ in blocks for r in rs}
    ) != 1:
        raise ValueError("Views must belong to one matched pair")
    n = sum(len(r["y"]) for rs, *_ in blocks for r in rs)
    with model.apply_to(trunk):
        if match:
            with torch.no_grad():
                previous = torch.cat(
                    [first(net.complete(trunk, x, pos), rs) for rs, x, pos in blocks]
                )
            delta = direction(previous)
        start = 0
        sums = []
        hs = []
        for rs, x, pos in blocks:
            h = net.complete(trunk, x, pos)
            last = first(h, rs)
            costs = speaking(trunk, h, rs)
            loss = costs[0] / 8
            if match:
                # The dot product is a VJP device. Report the paired objective itself below.
                loss = loss + (last * delta[start : start + len(rs)]).sum()
            loss.backward()
            hs.append(last.detach())
            sums.append(costs.detach())
            start += len(rs)
            del h, last, costs, loss
    observed = torch.cat(hs)
    if match and not torch.equal(previous, observed):
        raise ArithmeticError("Recomputation changed hidden states")
    cond, hit = paired(observed)
    return torch.cat(
        (torch.stack(sums).double().sum(0), torch.stack((cond, hit)).double())
    ), n


def update(trunk, model, op, batches, arm, step, total):
    if arm not in FITS:
        raise ValueError(arm)
    lr = rate(step, total)
    op.zero_grad(set_to_none=True)
    op.param_groups[0]["lr"] = lr
    vals, n = gradient(trunk, model, list(batches), arm == "match")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    op.step()
    ce, nats, pair, hit, raw = torch.cat(
        (vals, norm.detach().double().reshape(1))
    ).tolist()
    result = dict(
        step=step,
        lr=lr,
        ce=ce / 8,
        labels=n,
        token_nats=nats / n,
        pair=pair,
        hit=hit,
        norm=raw,
    )
    if not all(math.isfinite(v) for v in result.values()):
        raise ArithmeticError("Numerical fault during update")
    return result
