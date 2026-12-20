"""Teacher-forced visual prediction. Only the training loss reads the target distribution."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from equisymbol.visual_dialogue import lookback as look, network as net, prompt
from research.visual_dialogue import learn
from .study import SEED, FITS


@dataclass
class Positions:
    bounds: list
    indices: torch.Tensor
    content: torch.Tensor
    emit: torch.Tensor
    take: torch.Tensor
    weight: torch.Tensor
    labels: torch.Tensor
    teacher: torch.Tensor


def positions(rows, width, device):
    """The state at q-1 precedes the first word. Only q-1..q+L-2 are scored."""
    if not rows:
        raise ValueError("Empty batch")
    bounds = []
    lengths = []
    first = []
    values = []
    teach = []
    for i, r in enumerate(rows):
        src = r["student"]
        y = list(r["y"])
        start = len(src["ids"]) - 1
        if (
            start < 1
            or start + len(y) > width
            or len(y) < 2
            or y[-1] != prompt.END
            or any(t < 0 or t >= prompt.PAD for t in y[:-1])
            or len(r["locations"]) != len(y) - 1
        ):
            raise ValueError("Wrong answer, evidence count or position")
        n = src["planes"][0]["n"]
        a, b = look.span(src["ids"], n)
        if b > start:
            raise ValueError("Page must precede answer")
        bounds.append((a, b))
        lengths.append(len(y))
        first.append(start + i * width)
        values.extend(y[:-1] + [prompt.PAD + 1])
        for j, dist in enumerate(r["locations"]):
            if (
                not dist
                or len({k for k, _ in dist}) != len(dist)
                or any(k < 0 or k >= n or not 0 < v <= 1 for k, v in dist)
                or abs(math.fsum(v for _, v in dist) - 1) > 1e-6
            ):
                raise ValueError("Invalid target distribution")
            teach.extend((i, j, k, v) for k, v in dist)
    t = max(lengths)
    # Build masks once on the host. No synchronization on data-dependent shapes.
    import numpy as np

    labels = np.zeros((len(rows), t, max(b - a for a, b in bounds)), dtype=np.float32)
    for i, j, k, v in teach:
        labels[i, j, k] = v
    time = torch.arange(t)[None, :]
    lengths = torch.tensor(lengths)[:, None]
    valid = time < lengths
    ids = (torch.tensor(first)[:, None] + time).masked_fill(~valid, 0)
    return Positions(
        bounds,
        ids.to(device),
        (time + 1 < lengths).to(device),
        ids[valid].to(device),
        torch.nonzero(valid.flatten(), as_tuple=True)[0].to(device),
        (valid.float() / lengths)[valid].to(device),
        torch.tensor(values, device=device),
        torch.from_numpy(labels).to(device),
    )


def apply(states, eye, memory, index, mute=False):
    flat = states.flatten(0, 1)
    spoken = flat[index.indices]
    result, view = eye.act(spoken, memory, mute=mute)
    if mute:
        return states, view
    y = flat.index_copy(0, index.emit, result.flatten(0, 1)[index.take])
    return y.view_as(states), view


def complete(trunk, model, x, pos, index, *, mute=False):
    mem = model.look.store(x, index.bounds)
    visits = []

    def mode(block, args):
        states, result = apply(args[0], model.look, mem, index, mute)
        visits.append(result)
        return (states, *args[1:])

    mark = trunk.language_model.layers[look.LOOK].register_forward_pre_hook(mode)
    try:
        with model.writer.apply_to(trunk):
            h = net.complete(trunk, x, pos)
    finally:
        mark.remove()
    if len(visits) != 1:
        raise ArithmeticError("Missing or repeated visual residual")
    return h, visits[0], mem


def visual_terms(view, memory, index):
    target = index.teacher
    weight = index.content.float() / index.content.sum(-1, keepdim=True)
    safe = view.log_probabilities.masked_fill(~memory.valid[:, None, :], 0)
    kl = (target * (target.clamp_min(1e-30).log() - safe)).sum(-1)
    prediction = (view.feature - target @ memory.values).square().mean(-1)
    hits = (
        target.gather(-1, view.probabilities.argmax(dim=-1, keepdim=True)).squeeze(-1)
        > 0
    )
    return ((kl * weight).sum(), (prediction * weight).sum(), (hits * weight).sum())


def losses(trunk, model, rows, x, pos):
    index = positions(rows, x.shape[1], x.device)
    h, view, memory = complete(trunk, model, x, pos, index)
    states = h.flatten(0, 1)[index.emit]
    scores = learn.panel_logits(net.projector(trunk, states)).float()
    ce = F.cross_entropy(scores, index.labels, reduction="none")
    weights = index.weight
    kl, pred, hits = visual_terms(view, memory, index)
    return torch.stack(((ce * weights).sum(), kl, pred, hits, ce.sum()))


def rate(step, total):
    warm = max(1, math.ceil(total * 0.05))
    if not 1 <= step <= total or total < 2:
        raise ValueError("Invalid step")
    if step <= warm:
        return 2e-4 * step / warm
    return 2e-5 + 9e-5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def create(trunk):
    torch.manual_seed(SEED)
    model = look.Update(trunk).to(trunk.device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-4,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=trunk.device.type == "cuda",
    )
    return model, optimizer


def update(trunk, model, optimizer, batches, arm, step, total):
    if arm not in FITS:
        raise ValueError("Unknown condition")
    optimizer.zero_grad(set_to_none=True)
    lr = rate(step, total)
    optimizer.param_groups[0]["lr"] = lr
    sums = torch.zeros(5, dtype=torch.float64, device=trunk.device)
    n = nt = 0
    for rows, x, pos in batches:
        terms = losses(trunk, model, rows, x, pos)
        loss = terms[0] if arm == "write" else terms[0] + 0.1 * (terms[1] + terms[2])
        (loss / 16).backward()
        sums += terms.detach().double()
        n += len(rows)
        nt += sum(len(r["y"]) for r in rows)
        del terms, loss
    if n != 16:
        raise ValueError("Require complete updates")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    ce, kl, latent, hits, nats, bound = vals = torch.cat(
        (sums, norm.detach().double().reshape(1))
    ).tolist()
    if not all(math.isfinite(z) for z in vals):
        raise ArithmeticError("Non-finite update")
    return dict(
        step=step,
        lr=lr,
        labels=nt,
        ce=ce / n,
        kl=kl / n,
        latent=latent / n,
        hit=hits / n,
        norm=bound,
        token_nats=nats / nt,
    )
