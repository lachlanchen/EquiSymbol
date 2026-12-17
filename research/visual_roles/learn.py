"""Locate a reply and optionally predict the missing contextual states at all drawings."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from equisymbol.phrase_reader import Reader, D
from equisymbol.visual_roles import Update, evaluate, signs
from research.reading_transfer import interaction
from research.evidence_geometry import learning
from research.visual_phrases import initialize
from research.train_stream_glance import signature
from research.question_change import paths as d
from . import batches as b, course as c

ARMS = ("direct", "predict")
LABELS = (
    "questions",
    "pictures",
    "located",
    "pairs",
    "joint",
    "nll",
    "interaction",
    "distance",
    "objective",
    "norm",
)


def backbone(info, device):
    base = info["bindings"]["base"]
    path = c.reader.header("bound").parent / "reader.safetensors"
    d.check(path, base["weights"])
    size = d.read(initialize.OUT, b.prior.START)["size"]
    model = Reader(size)
    model.load_state_dict(load_file(path), strict=True)
    assert (
        signature(model) == base["signature"]
        and initialize.digest(model.book.codes.cpu()) == base["assignment"]
    )
    return model.eval().requires_grad_(False).to(device)


def at_words(field, trace):
    pos, _, _ = trace.unbind(2)
    address = pos.clamp_min(0) + field.sizes[:, :1]
    return field.marks.gather(1, address) & 1023


def targets(x, owner, trace, offset):
    """One equally weighted state per removed cell. A repeated owner gets its full count."""
    _, left, right = trace.unbind(2)
    begin = (left + offset)[..., None]
    end = (right + offset)[..., None]
    u = torch.arange(owner.shape[1], device=owner.device)[None, None, :]
    support = (begin <= u) & (u < end)
    index = owner[:, None, :].expand(-1, left.shape[1], -1)
    w = x.new_zeros((*left.shape, x.shape[1]), dtype=torch.float)
    w.scatter_add_(2, index, support.float())
    with torch.autocast("cuda", enabled=False):
        return F.normalize((w @ x.float()) / w.sum(-1, keepdim=True).clamp_min(1), dim=-1)


@torch.no_grad()
def reference(model, field, trace):
    owner, _, cells = model.features(field)
    states = model.context(field, owner, cells, 0.0)
    return targets(states, owner, trace, field.sizes[:, 0:1])


def error(estimate, truth, trace):
    active = trace[..., 0] >= 0
    d = (F.normalize(estimate.float(), dim=-1) - truth).square().sum(2) * active
    return d.sum(-1) / active.sum(-1).clamp_min(1)


class Learner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Invalid objective")
        self.adapter = Update()
        self.prediction = nn.Linear(D, D) if arm == "predict" else None
        if self.prediction is not None:
            nn.init.eye_(self.prediction.weight)
            nn.init.zeros_(self.prediction.bias)

    def forward(self, reader, field, trace):
        x, scores = evaluate(reader, self.adapter, field)
        if self.prediction is None:
            return scores, None
        destinations = at_words(field, trace)
        return scores, self.prediction(x.gather(1, destinations[..., None].expand(-1, -1, D)))


def rate(step, total):
    first = math.ceil(0.05 * total)
    return 0.0003 * (
        step / first
        if step <= first
        else 0.525 + 0.475 * math.cos(math.pi * (step - first) / (total - first))
    )


def start(arm, device):
    torch.manual_seed(c.SEED)
    net = Learner(arm).to(device)
    return net, torch.optim.AdamW(
        net.parameters(), lr=0.0003, betas=(0.9, 0.98), weight_decay=0.01, fused=device.type == "cuda"
    )


def losses(scores, new, answers, n, weight, auxiliary):
    nll, paired, _ = interaction.losses(scores, new.sizes, answers, n)
    a = weight[: 2 * n].view(n, 2).mean(-1)
    total = (weight * (nll + auxiliary)).mean() + learning.PAIR * (a * paired).sum() / max(1, n)
    return total, nll, paired


def update(net, opt, model, sample, step, i):
    field, gold, n, weight, trace = sample[i]
    opt.param_groups[0]["lr"] = rate(step, len(sample.plan))
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gold.is_cuda):
        if net.prediction is not None:
            original, _, _ = sample.clean[i]
            truth = reference(model, original, trace)
        score, estimate = net(model, field, trace)
    auxiliary = error(estimate, truth, trace) if estimate is not None else weight.new_zeros(weight.shape)
    value, nll, paired = losses(score, field, gold, n, weight, auxiliary)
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
