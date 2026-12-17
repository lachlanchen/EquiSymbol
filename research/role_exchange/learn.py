"""A frozen page reader teaches interval sets through four different placements."""

import torch
from torch import nn
from safetensors.torch import load_file

from equisymbol.visual_roles import Update, evaluate, signs
from research.question_change import paths as d
from research.evidence_geometry import learning
from research.reading_transfer import interaction
from research.visual_roles.learn import backbone, rate as peak, LABELS
from research.mark_transport.transport import transport
from . import course as c

__all__ = ("backbone", "update", "expand", "LABELS", "start", "ARMS", "projection", "cost", "learning")
ARMS = ("balanced", "mapped", "coupled")


class Learner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.adapter = Update()
        self.adapter.load_state_dict(load_file(d.check(c.PARENT, c.WEIGHTS)), strict=True)

    def forward(self, model, field):
        return evaluate(model, self.adapter, field)[1]


def start(arm, device):
    torch.manual_seed(c.SEED)
    net = Learner(arm).to(device)
    return net, torch.optim.AdamW(
        net.parameters(), lr=0.0001, betas=(0.9, 0.98), weight_decay=0.01, fused=device.type == "cuda"
    )


def expand(clean):
    """Each pair of unrestricted answers has the same teacher in all four variants."""
    return clean.reshape(-1, 2, clean.shape[1]).repeat(1, 4, 1).flatten(0, 1)


def projection(trace, sizes, width):
    # Outside the page we may map to zero as those intervals have zero mass.
    sites = torch.arange(width, device=trace.device)
    start = trace[:, :, 1] + sizes[:, 0:1]
    extent = (trace[:, :, 2] - trace[:, :, 1] - 1).clamp_min(0)
    removed = (sites - start[..., None]).clamp_min_(0).minimum(extent[..., None]).sum(1)
    dest = sites - removed
    return dest.masked_fill(sites >= sizes.sum(1, keepdim=True), 0)


def cost(nll, paired, weight, divergence, worst):
    # A question keeps its weight in all four placements, including corpus weights.
    weighted = (weight * nll).view(-1, 4, 2)
    loss = weighted.mean()
    if worst:
        loss = 0.5 * loss + 0.5 * weighted.amax(dim=1).mean()
    loss = loss + learning.PAIR * (paired * weight.view(-1, 2).mean(dim=1)).mean()
    return loss + (0.5 * 2**2) * (weight * divergence).mean()


def update(net, opt, model, sample, step, i):
    field, gold, n, weight, trace = sample[i]
    opt.param_groups[0]["lr"] = peak(step, len(sample.plan)) / 3
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gold.is_cuda):
        if net.arm != "balanced":
            with torch.no_grad():
                clean, _, _ = sample.clean[i]
                teacher = expand(model(clean))
                size = expand(clean.sizes)
                mapping = projection(trace, size, field.marks.size(1))
                del clean
        score = net(model, field)
    if net.arm != "balanced":
        divergence, _ = transport(score, teacher, None, size, mapping, False)
    else:
        divergence = weight.new_zeros(weight.shape)
    auxiliary = divergence
    nll, paired, _ = interaction.losses(score, field.sizes, gold, n)
    value = cost(nll, paired, weight, divergence, net.arm == "coupled")
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
    torch._assert_async(value.isfinite() & norm.isfinite(), "Invalid low rank update")
    opt.step()
    with torch.no_grad():
        location = score.argmax(1) - d.SPAN * field.sizes[:, 0]
        ok = ((gold >= 0) & (gold == location[:, None])).any(1)
        count = signs(field).sum()
        torch._assert_async(count == (trace[..., 0] >= 0).sum(), "Sign/position mismatch")
        return torch.stack(
            [
                score.new_tensor(len(gold)),
                count,
                ok.sum(),
                score.new_tensor(n),
                ok[: 2 * n].view(n, 2).all(1).sum(),
                nll.sum(),
                paired.sum(),
                auxiliary.sum(),
                value,
                norm,
            ]
        ).double()
