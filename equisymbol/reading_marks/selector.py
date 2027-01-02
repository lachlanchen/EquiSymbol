"""Select an interval at the original resolution, retaining both visual layers."""

import math
from dataclasses import dataclass
import torch
from equisymbol.paired_stream import PairedStrip
from . import field


@dataclass(frozen=True)
class Selection:
    strip: PairedStrip
    start: int
    stop: int
    text: str
    log_mass: float
    margin: float | None
    runs: int
    unassigned: int


def select(page, response, row):
    """Normalize over legal intervals. Only a singleton field lacks a rival."""
    assert len(page) == row.p
    view = response.detach().float().reshape(row.p + row.q, field.INTERVAL)
    legal = sum(min(field.INTERVAL, n) for n in range(1, row.p + 1))
    peak, k = view.flatten().max(0)
    top = view.flatten().topk(min(2, legal)).values
    gap = top[0] - top[-1]
    mass = peak - view.logsumexp((0, 1))
    summary = torch.stack(
        [k.float(), gap, mass, torch.isfinite(view).sum().float()]
    ).tolist()
    addr, margin, probability, count = summary
    if count != legal or not all(map(math.isfinite, summary)):
        raise ValueError("The field contains invalid interval scores")
    a, b = field.cut(addr, row.q, row.p)
    ink = page.select(a, b)
    return Selection(
        ink,
        a,
        b,
        field.spell(ink),
        probability,
        margin if legal > 1 else None,
        len(row.words),
        len(row.unknown),
    )


class Reader:
    def __init__(self, engine, net):
        self.engine = engine
        self.net = net.eval()
        self.device = next(net.parameters()).device

    @torch.inference_mode()
    def read(self, page, question):
        row = self.engine.encode(page, question)
        features = self.engine.batch([row], self.device)
        return select(page, self.net(features)[0], row)
