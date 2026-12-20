"""A training-only head predicts the representation of hidden typed words."""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.visual_dialogue.second_look import SecondLook, attend
from equisymbol.visual_dialogue import network
from research.visual_dialogue import learn

COUNT = 8
SEED = 1200389
ARMS = ("answer", "anticipate")
STEPS = 2048


def anchors(ids, content):
    """Positions of the successive eighths of the user. Never predict a role marker."""
    ids = tuple(ids)
    content = tuple(content)
    n = len(content)
    if n < COUNT:
        raise ValueError("Too short for eight target positions")
    starts = [i for i in range(len(ids) - n + 1) if ids[i : i + n] == content]
    if len(starts) != 1:
        raise ValueError("Missing or repeated user span")
    return [starts[0] + (k * n + COUNT - 1) // COUNT - 1 for k in range(1, COUNT + 1)]


class ReaderTraining(nn.Module):
    def __init__(self, width=2048, d=192, h=6):
        super().__init__()
        self.reader = SecondLook(width, d, h)
        self.heads = h
        self.queries = nn.Parameter(torch.randn(COUNT, d))
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.predict = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width, bias=False))

    def predict_typed(self, z, mask):
        q = self.queries.unsqueeze(0).expand(z.shape[0], -1, -1)
        k, v = self.kv(z).chunk(2, dim=-1)
        return self.predict(attend(q, k, v, mask, self.heads))


def contrast(prediction, typed, center):
    if (
        prediction.ndim != 3
        or prediction.shape != typed.shape
        or typed.size(1) != COUNT
        or center.shape != (typed.size(-1),)
    ):
        raise ValueError("Expect one teacher state per fractional endpoint")
    P = F.normalize(prediction.flatten(0, 1).float(), dim=-1)
    T = F.normalize(
        typed.detach().flatten(0, 1).float() - center.detach().float(), dim=-1
    )
    scores = (P @ T.T) / 0.07
    y = torch.arange(len(scores), device=P.device)
    loss = F.cross_entropy(scores, y, reduction="sum") / COUNT
    hit = (scores.detach().argmax(-1) == y).sum()
    return loss, hit


def rate(k):
    if not 1 <= k <= STEPS:
        raise ValueError("Invalid step")
    if k <= 96:
        return 0.0004 * k / 96
    return 0.0004 * (0.55 + 0.45 * math.cos(math.pi * (k - 96) / (STEPS - 96)))


def prepare(device, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(SEED)
    branch = ReaderTraining().to(device)
    if arm == "answer":
        branch.requires_grad_(False)
        branch.reader.requires_grad_(True)
    params = [x for x in branch.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    return branch, opt


def update(trunk, delta, model, opt, stream, arm, k, center):
    from research.parallel_reading.loss import action_losses, measurements

    assert arm in ARMS and not trunk.training and not delta.training
    lr = rate(k)
    for pg in opt.param_groups:
        pg["lr"] = lr
    opt.zero_grad(set_to_none=True)
    n = cnt = 0
    sums = torch.zeros(4, device=trunk.device)
    with delta.apply_to(trunk):
        for x, pos, typed, starts, labels in stream:
            prefix, z, mask = model.reader(x, starts)
            state = network.complete(trunk, prefix, pos)
            losses = action_losses(trunk, state, starts, labels)
            main = measurements(losses, labels, False)[0]
            prediction = correct = main.new_zeros(())
            if arm == "anticipate":
                prediction, correct = contrast(
                    model.predict_typed(z, mask), typed, center
                )
            ((main + 0.12 * prediction) / learn.EFFECTIVE).backward()
            sums += torch.stack((main, prediction, correct, losses.sum())).detach()
            n += len(starts)
            cnt += len(losses)
            del losses, main, prediction, state, z, prefix
    if n != learn.EFFECTIVE:
        raise ValueError("Incomplete optimizer batch")
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    a, b, hit, action = sums.tolist()
    return dict(
        k=k,
        requests=n,
        actions=cnt,
        lr=lr,
        main=a / n,
        extra=b / n if arm == "anticipate" else None,
        correct=int(hit) if arm == "anticipate" else None,
        avg_token=action / cnt,
        norm=float(norm),
    )
