"""A line camera with one legal alphabet and two possible scoring rules.

Column 0 denotes the CTC blank. The two smaller heads share visual evidence
across whole letters. Each CTC frame still has one normalizer.
"""

import math
import torch
from torch import nn
from equisymbol import line_encoder as enc
from . import alphabet as abc

MODES = ("flat", "parts")


class Frame(nn.Module):
    def __init__(self, mode, features):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown readout")
        self.mode = mode
        n = abc.COUNT if mode == "flat" else 1 + len(abc.BASES) + len(abc.ACCENTS)
        self.linear = nn.Linear(features, n)
        with torch.no_grad():
            # Equal initial whole-letter distributions in the two conditions.
            self.linear.weight.zero_()
            self.linear.bias.zero_()
            self.linear.bias[0] = math.log(2 * (abc.COUNT - 1))
        if mode == "parts":
            self.register_buffer("bases", torch.tensor(abc.BASE, dtype=torch.long) + 1)
            self.register_buffer(
                "marks", torch.tensor(abc.ACCENT, dtype=torch.long) + 1 + len(abc.BASES)
            )

    def forward(self, hidden):
        v = self.linear(hidden)
        if self.mode == "flat":
            return v
        letters = v.index_select(-1, self.bases) + v.index_select(-1, self.marks)
        return torch.cat((v[..., :1], letters), -1)


class Eye(nn.Module):
    """Only image samples reach the stem. There is no dictionary or character grid."""

    def __init__(self, mode):
        super().__init__()
        self.stem = nn.Sequential(
            enc.Scan(), *(enc.Read() for _ in range(enc.LAYERS)), nn.LayerNorm(enc.DIM)
        )
        self.head = Frame(mode, enc.DIM)

    def forward(self, pixels):
        return self.head(self.stem(pixels))


def collapse(path):
    """Retain the [begin,end) time of every nonblank run on the best path."""
    out = []
    last = 0
    for j, k in enumerate(path):
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < abc.COUNT:
            raise ValueError("Invalid frame")
        if k:
            if k != last:
                out.append((k, j, j + 1))
            else:
                out[-1] = (k, out[-1][1], j + 1)
        last = k
    return out
