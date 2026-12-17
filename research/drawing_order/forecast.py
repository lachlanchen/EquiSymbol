"""Training-only prediction of future visual objects at the first decoding step."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from equisymbol import glyph_composition as g
from .sources import LIMIT

ARMS = ("rehearse", "plan", "optical", "bag")


class Landmarks(NamedTuple):
    positions: torch.Tensor
    classes: torch.Tensor
    future: torch.Tensor


def incidence(classes, width):
    label = torch.arange(width, device=classes.device)
    return (classes[..., None] == label).float()


def allocation(logits, classes):
    """Normalize positions and sum physical aliases, allowing a row with no picture."""
    valid = classes >= 0
    safe = valid | (~valid.any(1, keepdim=True))
    p = logits.float().masked_fill(~safe[:, None, :], -torch.inf).softmax(-1)
    return p @ incidence(classes, classes.shape[1])


def expectation(arm, forecast, wanted, embedded=None):
    """Squared loss, number of active targets, loss in local unit coordinates."""
    active = wanted >= 0
    exact = incidence(wanted, forecast.shape[-1])
    delta = forecast - exact
    ordered = delta.square().sum(-1) * active
    if arm == "bag":
        center = exact.sum(1, keepdim=True) / active.sum(-1).clamp_min(1)[:, None, None]
        delta = forecast - center
    elif arm == "optical":
        if embedded is None:
            raise ValueError("Missing target representations")
        delta = delta @ embedded
    elif arm != "plan":
        raise ValueError("Unknown predictive objective")
    return (delta.square().sum(-1) * active).sum(), active.sum(), ordered.sum()


def class_features(cells, indices):
    positions, categories, _ = indices
    cols = cells.shape[-1]
    visible = cells.gather(1, positions.clamp_min(0)[..., None].expand(-1, -1, cols))
    names = incidence(categories, positions.shape[-1])
    # All copies use the same original 384-vector. Choose the first deterministically.
    first = names.argmax(1)[..., None].expand(-1, -1, cols)
    distinct = visible.detach().float().gather(1, first)
    return F.normalize(distinct, dim=-1) * names.any(1)[..., None]


class Future(nn.Module):
    def __init__(self, net, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.net = net
        self.arm = arm
        self.questions = nn.Linear(g.D, LIMIT * g.KEY) if arm != "rehearse" else None

    def observe(self, f):
        """Use the writer's unchanged visible loss. Read its first state without editing it."""
        values = []
        context = self.net.ready.register_forward_hook(lambda layer, x, y: values.append(y[:, 0]))
        try:
            env = self.net.encode(f.obs, f.length)
            v = self.net.visible(f.history, f.width[:, :-1])
            scores = self.net.decode(env, v)
        finally:
            context.remove()
        (first,) = values
        return env, first, scores

    def forward(self, f, indices):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=f.obs.is_cuda):
            env, first, score = self.observe(f)
            if self.questions is not None:
                keys = env.keys[:, 0].gather(
                    1, indices.positions.clamp_min(0)[..., None].expand(-1, -1, g.KEY)
                )
                query = self.questions(first).view(-1, LIMIT, g.KEY)
                evidence = g.bounded((query @ keys.transpose(1, 2)) * (g.KEY**-0.5))
        lp = g.log_mass(score, f.valid, f.width, f.starts, f.count, f.literal, combine=True)
        nll = -lp.masked_fill(~f.live, 0.0).sum()
        if self.questions is None:
            return (nll,) + (nll.new_zeros(()),) * 3
        distribution = allocation(evidence, indices.classes)
        vectors = class_features(f.obs, indices) if self.arm == "optical" else None
        return (nll, *expectation(self.arm, distribution, indices.future, vectors))
