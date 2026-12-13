"""Run both cosine laws with the memory layouts of their independent readers.

Concatenated views have stride 654 across positions. On a GPU a narrow view
of that array selects a different reduction kernel from a contiguous tensor.
Only the layout of the two input arrays to the original cosine routine
changes. The nine summaries and the trained gate keep their definitions.
"""

import torch
from .stream_match_router import (
    Routed,
    statement,
    cosine,
    prompt as original,
    OLD,
    NEW,
    CHANNELS,
    Prompt,
)


class Aligned(Routed):
    def components(self):
        views = torch.cat((self.features, self.coordinates), -1)
        z = views.gather(1, self.objects[:, :, None].expand(-1, -1, CHANNELS))
        earlier = self.index[:, None, :] < self.index[:, :, None]
        valid = earlier & self.present[:, None, :] & self.present[:, :, None]
        left = z[..., :OLD].contiguous()
        right = z[..., OLD : OLD + NEW].contiguous()
        p = cosine(left, left, valid)
        r = cosine(right, right, valid)
        w = torch.full_like(p[..., 0], 0.5) if self.compare is None else self.compare(statement(z, p, r))
        return p, r, w


def prompt(records, device, ordinary, hand, gate):
    data = original(records, device, ordinary, hand, gate)
    m = data.occurrences
    occ = Aligned(m.index, m.present, m.objects, m.features, m.coordinates, m.compare)
    return Prompt(data.tokens, data.lengths, occ)
