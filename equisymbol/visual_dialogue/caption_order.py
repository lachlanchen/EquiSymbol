"""Attend to two places in a pictured instruction and predict the requested order."""

from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

LOC = (0, 1, 2, 3, -2, -1)  # 0 hands the whole request to the page's address law.
UNITS = (
    ("drawing",),
    ("label",),
    ("type",),
    ("drawing", "label"),
    ("label", "drawing"),
    ("drawing", "type"),
    ("type", "drawing"),
)
WIDTH = 64
STATE = 48
LIMIT = 256


def sequence(shape, sites, reverse):
    """Integrate over all pairs of unit mentions with a linear prefix scan.

    The first column locates a figure, the others locate an original and an
    editable caption. A shared location has no intrinsic reading direction.
    """
    drawing = sites[..., 0]
    captions = sites[..., 1:]
    before = drawing.cumsum(1) - drawing * 0.5
    after = drawing.flip(1).cumsum(1).flip(1) - drawing * 0.5
    literal = (before.unsqueeze(-1) * captions).sum(1)
    inverted = (after.unsqueeze(-1) * captions).sum(1)
    forward, backward = (x[:, None] for x in (1 - reverse, reverse))
    a = literal * forward + inverted * backward
    b = literal * backward + inverted * forward
    grouped = shape[:, 3:, None] * torch.stack((a, b), -1)
    return torch.cat((shape[:, :3], grouped.flatten(1)), 1)


class Context(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * dilation, dilation=dilation)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, valid):
        y = self.conv((self.norm(x) * valid).transpose(1, 2))
        return x + self.out(F.gelu(y.transpose(1, 2)))


class Question(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(256, WIDTH), nn.LayerNorm(WIDTH))
        self.blocks = nn.ModuleList(Context(d) for d in (1, 2, 4))
        self.norm = nn.LayerNorm(WIDTH)
        # Identical forward and backward cells. Neither sees a pad before real ink.
        self.cell = nn.GRU(WIDTH, STATE, batch_first=True)
        self.sites = nn.Linear(2 * STATE, 3)
        self.aggregate = nn.Sequential(
            nn.LayerNorm(4 * STATE),
            nn.Linear(4 * STATE, 96),
            nn.GELU(),
            nn.Linear(96, len(LOC) + 6),
        )

    def forward(self, marks, lengths):
        # marks is a batch of normalized ink tiles, never token or character IDs.
        if (
            marks.ndim != 4
            or marks.shape[2:] != (16, 16)
            or marks.size(1) > LIMIT
            or lengths.shape != marks.shape[:1]
        ):
            raise ValueError("Expected a batch of short visible instructions")
        j = torch.arange(marks.size(1), device=marks.device)[None, :, None]
        valid = j < lengths[:, None, None]
        back = (lengths[:, None, None] - 1 - j).clamp_min(0)
        x = self.stem(marks.flatten(2))
        for layer in self.blocks:
            x = layer(x, valid)
        x = self.norm(x)
        rev = x.gather(1, back.expand_as(x))
        directions = self.cell(torch.cat((x, rev), dim=0))[0]
        left, right = directions.chunk(2)
        states = torch.cat((left, right.gather(1, back.expand_as(right))), dim=-1)
        site = self.sites(states).float().masked_fill(~valid, -torch.inf).softmax(1)
        average = (states * valid).sum(1) / lengths[:, None]
        largest = states.masked_fill(~valid, -torch.inf).amax(1)
        info = self.aggregate(torch.cat((average, largest), dim=1)).float()
        scope, layout, flip = info.split([len(LOC), 5, 1], dim=1)
        reverse = flip.flatten()
        probs = sequence(layout.softmax(1), site, reverse.sigmoid())
        return scope, probs, reverse, site


def loss(result, where, units, inversion):
    scope, probs, reverse, _ = result
    ce = F.cross_entropy(scope, where)
    kind = F.nll_loss(probs.clamp_min(1e-25).log(), units)
    active = (units >= 3).float()
    order = (
        F.binary_cross_entropy_with_logits(reverse, inversion.float(), reduction="none")
        * active
    ).sum()
    return ce + kind + 0.25 * order / active.sum().clamp_min(1)
