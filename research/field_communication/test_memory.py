"""Check the interventions against literal alternative wirings."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from equisymbol import page_memory as mem
from equisymbol.scan_intervals import Windows
from .memory import physical, observe, SWITCHES
from .grade import effects, analysis


def example(q=33, n=1775):
    plan = Windows(q, n)
    weights = np.zeros((plan.count, 960), np.float32)
    sizes = []
    for j, (a, b) in enumerate(plan):
        sizes.append([q, b - a])
        weights[j, q : q + b - a] = 1.0 / plan.coverage(
            np.arange(a, b), np.arange(a + 1, b + 1)
        )
    return sizes, weights


def test_weighted():
    for q, n in [(36, 45), (21, 3000), (861, 302)]:
        sizes, w = example(q, n)
        v = physical(sizes, w)
        assert v["marks"] == n and v["vote_error"] < 2e-6
        w[0, q - 1] = 0.02
        with pytest.raises(ValueError):
            physical(sizes, w)
    sizes, w = example()
    w[0, -1] = 1.0
    with pytest.raises(ValueError):
        physical(sizes, w)


class Sensor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.arm = "page"
        self.memory = torch.nn.ModuleList([mem.Memory(), mem.Memory()])
        for m in self.memory:
            torch.nn.init.xavier_normal_(m.project.weight)

    def forward(self, scan):
        x = scan.h
        for layer in self.memory:
            x = layer(x, scan.xy, scan.mass, scan.requests, 1)
        return x


@pytest.mark.parametrize("n", [180, 2200])
@torch.inference_mode()
def test_memory(n):
    torch.manual_seed(7)
    sizes, w = example(n=n)
    m = len(sizes)
    a = Sensor().eval()
    x = SimpleNamespace(
        field=SimpleNamespace(sizes=torch.tensor(sizes)),
        coverage=torch.tensor(w),
        count=1,
        requests=torch.zeros(m, dtype=torch.int64),
        xy=torch.randn(m, 4, mem.LAYOUT),
        h=torch.randn(m, 4, mem.D),
        mass=torch.tensor([[0.0, 0.5, 1, 2]] * m),
    )
    original = a(x)
    calls = {}
    for key in SWITCHES:
        with observe(a, key) as rec:
            calls[key] = a(x)
        y = x.h
        for switch, layer in zip(key, a.memory, strict=True):
            if switch == "0":
                y = layer(y, x.xy, x.mass, torch.arange(m), m)
            else:
                y = layer(y, x.xy, x.mass, x.requests, 1)
        assert (
            torch.equal(y, calls[key])
            and rec["windows"] == m
            and rec["view_error"] < 1e-5
        )
    assert torch.equal(a(x), original) and torch.equal(calls["11"], original)
    assert torch.equal(calls["00"], original) == (n == 180)
    if n > 960:
        assert not torch.equal(calls["10"], calls["01"])
    assert not a._forward_pre_hooks and not a.memory[0].keys._forward_hooks


def test_switch_sum():
    vals = effects([0.8, 0.4, 0.3, 0.1])
    assert vals["total"] == pytest.approx(0.7) and vals["interaction"] == pytest.approx(
        0.2
    )
    assert vals["early"] == pytest.approx(0.4) and vals["late"] == pytest.approx(0.3)

    def row(k, y, w=2):
        return dict(
            document=k,
            windows=w,
            clean=k == 3,
            ink=False,
            moved=False,
            spelling=False,
            projected=False,
            scores={s: dict(exact=v, anls=v) for s, v in zip(SWITCHES, y, strict=True)},
        )

    items = [
        row(1, [1, 1, 0, 0]),
        row(1, [0, 0, 0, 0]),
        row(2, [1, 0, 0, 0]),
        row(3, [1] * 4, 1),
    ]
    stats = analysis(items, 2000)
    primary = stats["samples"]["multiple"]
    assert primary["documents"] == 2 and primary["n"] == 3
    assert stats["primary"] == "gain" and primary["anls"]["effects"]["total"][
        "interval"
    ] == [0.5, 1.0]
    assert stats["samples"]["clean_multiple"] == dict(n=0)
