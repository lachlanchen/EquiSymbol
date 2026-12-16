"""CPU fixtures exercise the full update and reload path without a dataset."""

import math
import numpy as np
import pytest
import torch
from research.reading_across_pages import fit


def test_all_admissible_titles_have_mass():
    model = fit.m.PairIndex()
    x = torch.zeros((2, 10, 11, 96))
    y = torch.tensor([[4, 1, 2], [6, 0, 1]])
    loss, correct = fit.step(model, x, y, False)
    assert loss.item() == pytest.approx((math.log(6) + math.log(15)) / 2)
    assert int(correct) == 1
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert fit.rate(5, 100) == pytest.approx(0.002)
    assert fit.rate(100, 100) == pytest.approx(0.0001)


def test_matched_order_and_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.f, "DIR", tmp_path)
    monkeypatch.setattr(fit, "EPOCHS", 3)
    monkeypatch.setattr(fit, "BATCH", 4)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    n = 13
    shape = [n, 4, 5, 96]
    x = np.random.default_rng(29).random(shape, dtype=np.float32)
    np.save(tmp_path / fit.f.FILES[0], x)
    np.save(tmp_path / fit.f.FILES[1], np.tile([4, 1, 3], (n, 1)).astype("i4"))
    a = fit.fit("individual", dict(shape=shape), None, "cpu", tmp_path / "a")
    b = fit.fit("linked", dict(shape=shape), a, "cpu", tmp_path / "b")
    assert a["steps"] == b["steps"] == 12
    assert a["initial"] == b["initial"] and a["terminal"] != b["terminal"]
    assert [r["order"] for r in a["records"]] == [r["order"] for r in b["records"]]
    a["records"][0]["order"] = "different"
    with pytest.raises(ValueError, match="presentations"):
        fit.fit("linked", dict(shape=shape), a, "cpu", tmp_path / "failed")
