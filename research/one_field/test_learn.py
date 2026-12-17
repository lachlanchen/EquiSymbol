from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from . import learn as l


def test_time_admission():
    tasks = [(i, l.course.Selection((n,), 1, 32)) for i in range(6) for n in range(50)]
    speeds = {k: dict(times=[t] * 128) for k, t in zip(l.c.ORDER, (1.0, 2.0, 8.0))}
    report = l.budget(speeds, tasks)
    assert report["epochs"] == 4 and report["steps"] == 200
    speeds["aligned"]["times"] = [36.0] * 128
    assert l.budget(speeds, tasks)["steps"] == 0
    del speeds["next"]
    with pytest.raises(ValueError):
        l.budget(speeds, tasks)


def test_control_retains_shared_body_across_a_real_step():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        body = l.grouped_reading.Field("deletion").eval().requires_grad_(False)
        shared = l.io.signature(body)
        net = l.f.Document(body).train()
        values = torch.randint(1, 8, (5, 64))
        info = l.f.scan_reader.Field(
            values,
            torch.randint(255, (5, 64, 18), dtype=torch.uint8),
            torch.randint(-127, 127, (5, 64, 5), dtype=torch.int8),
            torch.tensor([[9, 55]] * 5),
        )
        item = l.course.Selection((0, 1, 2), 5, 64)
        assert l.course.digest([(0, item)])[0] == 1
        batch = l.course.PageBatch(
            info,
            torch.zeros(5, 64 * 96),
            torch.tensor([0, 0, 0, 1, 2]),
            3,
            torch.tensor([[960], [-1], [12 * 96 + 8], [15 * 96], [13 * 96 + 5]]),
            torch.tensor([0.8, 1.0, 0.5]),
        )
        data = SimpleNamespace(
            bank=torch.randn(8, 384), batch=lambda _: batch, device=torch.device("cpu")
        )
        assert l.zero(net, data, item)["float"] == [5, 64 * 96]
        holder = nn.ParameterList(list(net.additional().values()))
        first = l.io.signature(holder)
        opt = torch.optim.AdamW(holder.parameters(), lr=0.001)
        for i in range(1, 4):
            vals, n = l.step(net, opt, item, data, i, 20)
            assert np.isfinite(vals.numpy()).all() and n == 3 and vals[2] > 0
            assert l.check_grads(net, i > 1)
        assert l.io.signature(holder) != first and l.io.signature(body) == shared
        clone = l.f.Document(body).assign(l.weights(net))
        assert l.io.signature(clone) == l.io.signature(net)
