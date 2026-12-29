"""Integration of the actual sampler, transport and optimization controls on CPU."""

from time import perf_counter
import numpy as np
import torch
import pytest
from research.glyph_measure import preflight, course, loss, train, study as s
from research.ink_span import optics
from equisymbol.ink_span.eye import Eye


def test_preflight_and_capture():
    torch.manual_seed(341)
    n = s.BATCH
    keys = torch.randint(0, 49, (n, s.SIZE))
    from types import SimpleNamespace

    bank = SimpleNamespace(
        tiles=torch.randint(0, 255, (9, 49, 32, 32), dtype=torch.uint8),
        widths=torch.randint(9, 33, (9, 49)),
    )
    batch = course.place(bank, keys, torch.arange(n) % 3 != 0)
    target, measure = preflight.verify(batch)
    assert measure["checks"] == n * s.SIZE and measure["natural"] == 42
    net = Eye(49)
    details = preflight.analytic(net, batch, target)
    assert details["gradient"] < 1e-12 and details["point_error"] <= 5e-6
    small = {k: v[:3] for k, v in batch.items()}
    _, trial = loss.objective(net, small, "flow", False)
    row = torch.cat([trial, torch.tensor([1.2])])
    log = train.summarize([row, row], 2, perf_counter())
    assert log["real"] == 4 and log["max_edge"] <= optics.WIDTH
    assert list(log["mean"]) == [*loss.STATS, "norm"]
    for i in (-1, -2, -3, -4):
        bad = row.clone()
        bad[i] = np.nan if i == -1 else 966
        with pytest.raises(AssertionError):
            train.summarize([row, bad], 2, perf_counter())
