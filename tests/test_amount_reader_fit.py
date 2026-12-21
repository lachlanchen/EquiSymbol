"""All four optimization paths on manufactured marks, offline on one CPU."""

from types import SimpleNamespace
import numpy as np
import pytest
from safetensors.torch import load
import torch
from equisymbol.visual_dialogue import amount_lens as m
from research.amount_reader import fit as f


@pytest.fixture(scope="module")
def synthetic():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    data = torch.randint(10, 220, (2, 1, 1536, 1024), dtype=torch.uint8)
    sample = dict(
        candidates=[dict(geometry=[0.5, 0.8, 0.12, 0.025, 0.01], amount="19.00")],
        values=[
            dict(status="absent"),
            dict(status="absent"),
            dict(status="present", target="19.00", ids=[0]),
            dict(status="absent"),
            dict(status="absent"),
        ],
    )
    return data, [sample] * len(data)


def test_schedule():
    for name, plan in f.CONFIG.items():
        assert f.rate(plan, plan.n - 1) == pytest.approx(0.05 * plan.peak)
        assert f.rate(plan, plan.n // 20 - 1) == pytest.approx(plan.peak)
        assert min(f.rate(plan, j) for j in range(plan.n)) > 0
        keys = f.plan_indices(name, plan, 800, f.s.SEED)
        assert keys.shape == (plan.n, plan.batch)
        assert np.all(keys[:, : plan.batch // 2] < 800)
        if name == "pen":
            assert np.all(keys[:, plan.batch // 2 :] >= 800)
        else:
            assert sorted(keys.ravel()[:800]) == list(range(800))


def train(arm, batch, matched=None):
    device = torch.device("cpu")
    torch.manual_seed(104)
    net = f.make(arm).train().to(device, memory_format=torch.channels_last)
    compressed, receipt = f.learn(
        arm, net, SimpleNamespace(device=device), *batch, f.Plan(2, 2, 0.0002), matched
    )
    state = load(compressed)
    net.load_state_dict(state, strict=True)
    assert all(v.isfinite().all() for v in state.values())
    assert receipt["steps"] == 2
    return receipt


def test_detector(synthetic):
    x, rows = synthetic
    train("detector", f.prepare("detector", x, rows))


def test_pen(synthetic, monkeypatch):
    monkeypatch.setattr(f, "N_PRINT", 4)
    monkeypatch.setattr(
        f.strips,
        "examples",
        lambda n: (np.zeros((n, *m.STRIP), np.uint8), ["55.66"] * n),
    )
    train("pen", f.prepare("pen", *synthetic))


def test_heads(synthetic):
    x, rows = synthetic
    g, roles = f.t.index(rows, x.device)
    detector = m.Retina().eval()
    a = f.role_batches(x, g, roles, "independent", detector)
    b = f.role_batches(x, g, roles, "joint", detector)
    original = train("independent", a)
    changed = train("joint", b, original)
    assert original["init"] == changed["init"] and original["draws"] == changed["draws"]
    assert original["inputs"] == changed["inputs"]
    with pytest.raises(ValueError, match="init"):
        train("joint", b, original | {"init": ""})
