# ruff: noqa: F811
import functools
import pytest
import torch

from test_ink_prediction import hierarchy
from test_shared_reader import loaded  # noqa: F401
from test_visual_lessons import single_block
from test_visual_lessons_train import collection
from equisymbol import train_sightline as cli
from equisymbol.visual_dialogue import (
    ink_prediction as ink,
    proper_prediction as power,
    lesson_training as tr,
    network,
)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_gradient(shuffle, whole):
    h = ink.Hierarchy.load(shuffle) if whole else hierarchy(shuffle)
    w = len(h.order)
    g = torch.Generator().manual_seed(1200419)
    rows = 3 if whole else 128
    x, t = [
        torch.randn(rows, w, dtype=torch.double, generator=g)
        .mul_(3.25)
        .requires_grad_()
        for _ in range(2)
    ]
    y = torch.randint(0, w, (rows,), generator=g)
    y[:2] = torch.tensor([w - 1, w - 2])
    val = power.literal(x, t, y, h)
    val.sum().backward()
    m, derivative = power.values_and_gradient(x, t, y, h)
    assert t.grad is None and not derivative.requires_grad
    assert (m["levels"] >= 0).all()
    torch.testing.assert_close(val, m["ce"] + m["levels"].mean(1), atol=1e-13, rtol=0)
    torch.testing.assert_close(x.grad, derivative, atol=1e-13, rtol=0)
    assert derivative.sum(-1).abs().max() < 1e-12


def test_opaque_underflow():
    h = hierarchy()
    q = torch.tensor([[0.0, -1000.0, -9999.0, -1e9, -2e3, -1e5, -1e5]])
    t = torch.flip(q, (1,))
    info, d = power.values_and_gradient(q, t, torch.tensor([5]), h)
    assert torch.isfinite(info["levels"]).all() and torch.isfinite(d).all()
    assert d[0][0] == 1.0 and d[0][5] == -1.0


def test_truth_and_correction():
    h = hierarchy()
    p = torch.tensor([0.01, 0.30, 0.11, 0.12, 0.29, 0.14, 0.03], dtype=torch.double)
    z = p.log().repeat(len(p), 1)
    y = torch.arange(len(p))
    _, power_grad = power.values_and_gradient(z, z, y, h)
    _, old_grad = ink.values_and_gradient(z, z, y, h)
    assert (p @ power_grad).abs().max() < 2e-15
    assert (p @ old_grad).abs().max() > 1e-4


def test_training_and_resume(loaded, monkeypatch, tmp_path):
    single_block(monkeypatch)
    monkeypatch.setattr(
        network, "Update", functools.partial(network.Update, blocks=1, rank=7)
    )
    loaded.net.eval().requires_grad_(False)
    loaded.about["revision"] = "example"
    source = collection(tmp_path)
    folder = tmp_path / "reader"
    settings = tr.Settings(batch=2, score="power")
    first = tr.fit(loaded, source, folder, settings=settings, pause=1)
    with pytest.raises(ValueError, match="settings changed"):
        tr.fit(loaded, source, folder, settings=tr.Settings(batch=2), resume=True)
    r = tr.fit(loaded, source, folder, settings=settings, resume=True)
    assert first["checkpoint"] == r["restored"]
    assert (
        r["weights"]
        == tr.fit(loaded, source, tmp_path / "uninterrupted", settings=settings)[
            "weights"
        ]
    )
    assert (
        r["weights"]
        != tr.fit(loaded, source, tmp_path / "affinity", settings=tr.Settings(batch=2))[
            "weights"
        ]
    )
    for mode in ["power", "affinity"]:
        assert (
            cli.arguments(
                ["fit", "a.jsonl", str(tmp_path / "new"), "--score", mode]
            ).score
            == mode
        )
