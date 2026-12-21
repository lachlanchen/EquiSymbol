import pytest
import torch
import numpy as np
from PIL import Image

from research.retained_sheet import fit, study as s, checks
from equisymbol.visual_dialogue import site_estimator as e


def test_complete_schedule():
    seq = list(fit.schedule())
    assert len(seq) == fit.STEPS == s.STEPS == 1152
    assert seq == list(fit.schedule())
    for epoch in range(fit.EPOCHS):
        assert sorted(i for j, idx in seq if j == epoch for i in idx) == list(
            range(s.N)
        )
    assert fit.rate(1) == pytest.approx(fit.PEAK / 58)
    assert fit.rate(58) == fit.PEAK and fit.rate(s.STEPS) == 0.0
    with pytest.raises(ValueError):
        fit.rate(0)


def test_mean_page_gradient():
    torch.manual_seed(1200426)
    batch = [
        (torch.randn(n, 6), (n, 1), torch.rand(n + 1, 2).softmax(0)) for n in [9, 23, 3]
    ]
    m = e.Estimator(6, 8)
    opt = torch.optim.AdamW(m.parameters(), lr=fit.PEAK)
    expected = sum(m.objective(*sample) for sample in batch) / 3
    params = list(m.parameters())
    old = params[0].detach().clone()
    norm = torch.cat(
        [g.flatten() for g in torch.autograd.grad(expected, params)]
    ).norm()
    entry = fit.learn(m, opt, "cpu", batch, 80)
    assert entry["grad"] == pytest.approx(float(norm))
    assert entry["loss"] == pytest.approx(expected.item())
    assert not torch.equal(params[0], old)


def test_realised_change_and_predicted_regret():
    gen = np.random.default_rng(1200426)
    rows = []
    for _ in range(100):
        n, k = 25, 8
        image = Image.new("L", (96, 96))
        x = gen.random((n + 1, 2)).astype(np.float32)
        estimates = x + gen.random((n + 1, 2)).astype(np.float32)
        plans = {
            m: e.choose(m, (5, 5), image=image, prediction=estimates, budget=k)
            for m in e.THIN
        }
        actual = checks.local(x, plans["response"].keep)
        check = dict(retained=actual["reserve"], observed=actual["ratio"])
        area = np.ones(n) / n
        out = checks.decisions(x, check, plans, area)
        assert out["response_gap"] <= out["regret_bound"] + 1e-10
        assert out["bound_slack"] == 0 and out["oracle_area"] == pytest.approx(k / n)
        rows.append(out)
        with pytest.raises(ArithmeticError):
            checks.decisions(
                x, check | dict(observed=check["observed"] + 0.1), plans, area
            )
    s = checks.summary(rows)
    assert s["n"] == 100 and 0 < s["exchanges"]["mean"] < 8
    assert s["arms"]["response"]["gap"]["min"] >= -1e-10
