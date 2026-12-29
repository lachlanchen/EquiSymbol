"""The role reader in two passes. Erase observations before any page attention."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.visual_dialogue import amount_lens as m

DIM = 224


def content(net, bands, geo):
    return net.encoder(m.surround(bands)).reshape(*geo.shape[:2], -1)


def hidden(net, vision, geo, attributes, holes=None):
    if holes is not None:
        # Geometry remains available. The representation of each hidden site
        # has no direct path from either its band or its predicted classes.
        vision = vision.masked_fill(holes.unsqueeze(-1), 0)
        attributes = attributes.masked_fill(holes.unsqueeze(-1), 0)
    cx, cy, w, h, r = geo.unbind(-1)
    loc = torch.stack(((cx - 0.5) * 3, (cy - 0.5) * 3, w * 6, h * 32, r * 12), dim=2)
    position = net.position(torch.cat((loc, attributes), dim=2))
    objects = torch.cat((vision, position), dim=2)
    slots = torch.cat((net.empty.expand(len(geo), -1, -1), objects), dim=1)
    return net.decide[0](net.context(slots))


def relative(x):
    z = x.float()
    return F.normalize(z - z.mean(dim=1, keepdim=True), dim=2, eps=1e-8)


def auxiliary(predicted, target, holes):
    unit = F.normalize(predicted.float(), dim=-1, eps=1e-8)
    distances = 1 - (unit * target.float()).sum(-1)
    return (distances * holes).sum() / holes.sum().clamp_min(1)


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader = m.Allocation()
        self.forecast = nn.Linear(DIM, DIM)

    def forward(self, band, geo, attributes, holes):
        net = self.reader
        vision = content(net, band, geo)
        full = hidden(net, vision, geo, attributes)
        decisions = net.decide[1](full).transpose(1, 2).float()
        local = net.local(vision).float()
        blind = hidden(net, vision, geo, attributes, holes)[:, 1:]
        return decisions, local, self.forecast(blind)
