"""Admit the matched training schedule before any performance scores."""

import pytest
import numpy as np
import torch
from research import schedule_stream_visible as y
from research import stream_cursive_loop as loop
from research import train_stream_cursive as train
from research import measure_stream_cursive as probe
from research.stream_legend import sha


def layers(a, b):
    bank = [
        y.Schedule(np.arange(3, dtype="<u4"), np.asarray([(0, 3, 32, 4, 0, 6, 12, 10)], dtype=y.ROW))
        for _ in y.STAGES
    ]
    dual = {
        arm: dict(trace=[{}, {}] + [dict(mean=v) for k in bank])
        for arm, v in zip(loop.ARMS, (a, b), strict=True)
    }
    return train.choose(bank, dual)


@pytest.mark.parametrize(
    "a,b,n,matched",
    [(12, 13, 5, True), (3000, 3300, 4, True), (30, 15000, 5, False), (5500, 50, 2, True)],
)
def test_common(a, b, n, matched):
    batch, info = layers(a, b)
    assert info["matched"] is matched and info["stages"] == n
    assert len(batch.batch) == n and info["requests"] == 3 * n and info["actions"] == 6 * n
    assert len(batch.rows) == 3 * n
    assert info["seconds"] <= loop.SECONDS
    assert sorted(batch.batch["p"]) == list(range(0, 3 * n, 3))
    assert info["seconds"] == n * (max(a, b) if matched else a)


def test_invalid():
    for n in [0, -1, float("nan"), float("inf"), loop.SECONDS + 1]:
        with pytest.raises(ValueError):
            layers(n, 4)
    with pytest.raises(ValueError):
        train.paths("other")
    a = torch.tensor([0.1, 2.0])
    assert probe.comparison({"a": a}, {"a": a + 1e-7})["maximum"] > 0
    with pytest.raises(ArithmeticError):
        probe.comparison({"a": a}, {"a": a + 1e-3})
    with pytest.raises(ValueError):
        probe.comparison({"a": a}, {"b": a})


def test_rates():
    assert loop.rates(3, 100) == loop.BASE
    assert loop.rates(1, 100)["page"] == pytest.approx(0.0002 / 3)
    assert loop.rates(100, 100)["decoder"] == pytest.approx(0.0006 * 0.08)
    assert loop.check == loop.prior.check
    assert sha(loop.PUBLIC / "design.md") == loop.REG
    assert sha(y.CARD) == loop.BATCHES and sha(y.data.PUBLIC / "schedule.json") == loop.BASELINE
    assert loop.SECONDS == 14400
    assert set(loop.sources()) >= set(loop.prior.sources())
    assert np.all(y.S % 4 == 0) and y.S[-1] == 4096
