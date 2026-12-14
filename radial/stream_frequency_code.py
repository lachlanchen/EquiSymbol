"""An image bank with shared coordinates and a few individually weighted images.

An assignment overrides a shared row. The output is one ordinary probability
law over physical images, without a preliminary frequent/rare decision.
"""

from __future__ import annotations
import torch
from torch import nn
from torch.nn.functional import linear

from .stream_impressions import Sharpen, SIZE, BASE, WIDTH, check, mode_score


def expand(table, code):
    """Real-valued rows of the compiled classifier, including an optional bias column."""
    if table.ndim != 2 or code.ndim != 2 or code.shape[1] != 4 or len(table) % 4:
        raise ValueError("Need four coordinate tables and one legal code per output")
    t = table.view(4, len(table) // 4, -1)
    rows = t[0].index_select(0, code[:, 0])
    for j in range(1, 4):
        rows = rows + t[j].index_select(0, code[:, j])
    return rows


class FrequencyCode(Sharpen):
    """Keep the four original code rows for every image outside the direct set."""

    def __init__(self, direct, *, n=SIZE, base=BASE):
        places = tuple(direct)
        if (
            any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < n for i in places)
            or len(places) >= n
            or len(set(places)) != len(places)
        ):
            raise ValueError("Supply distinct legal print positions and retain at least one shared code")
        super().__init__("compact", n=n, base=base)
        self.mode = "allocated"
        self.register_buffer("direct", torch.tensor(places, dtype=torch.long))
        self.own = nn.Linear(WIDTH, len(places)) if places else None

    def sizes(self):
        sizes = super().sizes()
        sizes.update(
            individual=sum(p.numel() for p in self.own.parameters()) if self.own else 0,
            address_bytes=self.direct.numel() * self.direct.element_size(),
            compiled_rows=self.n * (WIDTH + 1),
        )
        return sizes

    def matrix(self):
        """Build transient weights, permitting gradients to all and only their incident rows."""
        w = expand(self.head.weight, self.code)
        b = expand(self.head.bias[:, None], self.code).view(-1)
        if self.own is not None:
            w = w.index_copy(0, self.direct, self.own.weight)
            b = b.index_copy(0, self.direct, self.own.bias)
        return w, b

    def multiply(self, features):
        return linear(features, *self.matrix())

    def features_of(self, x):
        check(x)
        return self.features(x.to(self.head.weight.dtype) * (1 / 255.0))

    def compiled(self, x):
        return self.multiply(self.features_of(x)).float()

    def components(self, features):
        shared = self.head(features)
        if self.own is None:
            return shared
        return torch.cat((shared, self.own(features)), dim=1)

    def combine(self, scores):
        if scores.ndim != 2 or scores.shape[1] != 4 * self.base + len(self.direct):
            raise ValueError("Malformed individual or coordinate scores")
        shared = scores[:, : 4 * self.base].reshape(-1, 4, self.base)
        result = mode_score(shared, self.code)
        if self.own is not None:
            result = result.index_copy(1, self.direct, scores[:, 4 * self.base :])
        return result

    def forward(self, x):
        return self.combine(self.components(self.features_of(x)).float())
