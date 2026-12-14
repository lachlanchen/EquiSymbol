"""Learn the shared reader using a frozen visual teacher at each stage.

Teacher probabilities and camera descriptors are never input to the student.
The optional image adapter is removed in span reading.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_glance import Field, Selector, PRETRAIN, AREA
from radial.stream_visual_encoder import pick
from radial.stream_scalar import RADIX
from radial.stream_image_pointer import marginal
from research.stream_visual_pretraining import HIDDEN, digit_loss

BODY_SEED = 821440
SHARED_SEED = 821441
QUESTION_SEED = 821442
DROPOUT_SEED = 821443
TEMPERATURE = 2.0
MICRO = 64
DRAW = (
    "loss",
    "hidden",
    "correct",
    "nll",
    "pixel_square",
    "direction",
    "divergence",
    "visible",
    "visible_correct",
)
READ = ("loss", "requests", "correct", "nll", "divergence", "teacher_correct")


class Student(nn.Module):
    """A small adapter to the unchanged numerical input of the original painter."""

    def __init__(self, field):
        super().__init__()
        self.field = field
        width = field.shape.output
        self.link = nn.Sequential(
            nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 256), nn.LayerNorm(256)
        )
        for m in self.link:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.04)
                nn.init.zeros_(m.bias)

    def forward(self, x, role, positions):
        if x.shape[-1] != AREA:
            raise ValueError("Teacher-only observations cannot enter the student")
        return self.link(pick(self.field(x, role), positions))


def make(arm, stage, pretrained=None):
    torch.manual_seed(BODY_SEED)
    field = Field(arm)
    if stage == "paint" and arm in PRETRAIN and pretrained is None:
        torch.manual_seed(SHARED_SEED)
        return Student(field)
    if stage != "find" or (pretrained is None) != (arm == "fresh"):
        raise ValueError("Incorrect training stage")
    if pretrained is not None:
        field.load_state_dict(
            {k[6:]: v for k, v in pretrained.items() if k.startswith("field.")}, strict=True
        )
    torch.manual_seed(QUESTION_SEED)
    return Selector(arm, field)


def divergence(scores, guide, temperature=TEMPERATURE, *, valid=None):
    """Per-example KL(guide||student) on the same finite support, scaled by T^2."""
    if scores.shape != guide.shape or temperature <= 0:
        raise ValueError("Incompatible class laws")
    left = scores.float() / temperature
    right = guide.detach().float() / temperature
    if valid is not None:
        if valid.shape != left.shape or valid.dtype != torch.bool:
            raise ValueError("Wrong interval support")
        left = left.masked_fill(~valid, -torch.inf)
        right = right.masked_fill(~valid, -torch.inf)
        torch._assert_async(valid.any(-1).all(), "Empty distribution")
    ps = F.log_softmax(left, -1)
    pg = F.log_softmax(right, -1)
    q = pg.exp()
    if valid is not None:
        # No product of zero and an undefined log ratio at forbidden indices.
        ps = ps.masked_fill(~valid, 0)
        pg = pg.masked_fill(~valid, 0)
    return (q * (pg - ps)).sum(-1) * temperature**2


def paint(net, mentor, task):
    if mentor.training or task.inputs.size(-1) != 384:
        raise ValueError("Use a frozen teacher and the original mask task")
    # No autocast cache leak from a prior no-grad teacher call into the student.
    with torch.no_grad():
        expected = pick(mentor.context(task.inputs, task.roles), task.sites)
        names = mentor.names(mentor.canvas(expected))
    h = net(task.inputs[..., 128:], task.roles, task.sites)
    ink = mentor.canvas(h)
    scores = mentor.names(ink)
    nll, hits = digit_loss(scores, task.targets)
    divergence_sum = sum(
        divergence(s, p)
        for s, p in zip(scores.float().split(RADIX, -1), names.float().split(RADIX, -1), strict=True)
    )
    geometry = 1 - F.cosine_similarity(h.float(), expected.float(), dim=-1)
    mse = (ink - task.ink).square().mean(-1)
    cost = nll + 24 * mse + 2 * geometry + 0.7 * divergence_sum
    hidden = task.valid[:, :HIDDEN]
    visible = task.valid[:, HIDDEN:]
    count = hidden.sum()
    known = visible.sum()
    loss = (cost[:, :HIDDEN] * hidden).sum() / count.clamp_min(1) + 0.12 * (
        cost[:, HIDDEN:] * visible
    ).sum() / known.clamp_min(1)
    with torch.no_grad():
        stats = [
            loss,
            count,
            *[(v[:, :HIDDEN] * hidden).sum() for v in (hits, nll, mse, geometry, divergence_sum)],
            known,
            (hits[:, HIDDEN:] * visible).sum(),
        ]
        return loss, torch.stack(stats).detach().double()


def find(net, mentor, page, truth, bank):
    if mentor.training or bank.size(1) != 384:
        raise ValueError("Use an original visual teacher on the training roster")
    with torch.no_grad():
        guide = mentor(page, bank)
    scores = net(page, bank[:, 128:])
    legal = guide > -torch.inf
    torch._assert_async((legal == (scores > -torch.inf)).all(), "Inconsistent support")
    torch._assert_async(torch.isfinite(guide.masked_fill(~legal, 0)).all(), "Nonfinite guide")
    nll = marginal(scores, truth)
    soft = divergence(scores, guide, valid=legal)
    loss = (nll + 0.5 * soft).mean()
    with torch.no_grad():

        def hits(values):
            return (values.argmax(-1, keepdim=True) == truth).any(1).sum()

        stats = [
            loss * len(scores),
            scores.new_tensor(len(scores)),
            hits(scores),
            nll.sum(),
            soft.sum(),
            hits(guide),
        ]
        return loss, torch.stack(stats).detach().double()


def setup(net, stage, device):
    net.train().to(device)
    groups = {}
    for name, p in net.named_parameters():
        if stage == "paint":
            rate = 0.0012
        else:
            rate = 0.0003 if name.startswith("field.") and net.arm != "fresh" else 0.0008
        key = (rate, 0.10 if p.ndim >= 2 else 0.0)
        groups.setdefault(key, []).append(p)
    opts = [
        dict(params=tensors, lr=k, peak=k, weight_decay=decay) for (k, decay), tensors in groups.items()
    ]
    torch.manual_seed(DROPOUT_SEED)
    return torch.optim.AdamW(
        opts, lr=0.0008, betas=(0.9, 0.95), fused=torch.device(device).type == "cuda"
    )


def step_size(i, total):
    if not 1 <= i <= total or total < 32:
        raise ValueError("Invalid schedule")
    warm = round(0.05 * total)
    if i <= warm:
        return i / warm
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (i - warm) / (total - warm)))


def update(net, opt, stage, i, total, produce, cuda=True):
    for g in opt.param_groups:
        g["lr"] = g["peak"] * step_size(i, total)
    opt.zero_grad(set_to_none=True)
    if stage not in ("paint", "find"):
        raise ValueError("Unknown objective")
    units = 2 if stage == "paint" else 1
    stats = None
    for part in range(units):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            loss, metrics = produce(part)
        (loss / units).backward()
        stats = metrics if stats is None else stats + metrics
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    torch._assert_async(torch.isfinite(stats).all() & torch.isfinite(norm), "Nonfinite objective")
    opt.step()
    if stage == "paint":
        stats[0] /= units
    return torch.cat((stats, norm.detach().double().view(1)))


def summary(stage, values, updates):
    labels = DRAW if stage == "paint" else READ
    x = dict(zip((*labels, "norm"), values.tolist(), strict=True))
    x["mean_norm"] = x.pop("norm") / updates
    if stage == "paint":
        x["mean_loss"] = x["loss"] / updates
        x["exact"] = x["correct"] / max(x["hidden"], 1)
        x["visible_exact"] = x["visible_correct"] / max(x["visible"], 1)
    else:
        x["mean_loss"] = x["loss"] / x["requests"]
        x["exact"] = x["correct"] / x["requests"]
        x["teacher"] = x["teacher_correct"] / x["requests"]
    return x
