"""Check the invariants behind proposal comparison without training assets."""

import numpy as np
import pytest
import torch

from equisymbol import cross_page as reader
from equisymbol.ink_span.context import Reader
from research.cross_page import fit, fit_data, fixture, reserve
from research.reading_navigation.lessons import TABLE


def test_all_intervals_and_gradients():
    assert fixture.all_checks()["loss"]["gradient_error"] < 1e-13


def test_one_window_is_the_native_decision():
    torch.manual_seed(432)
    model = Reader(31, depth=1).eval()
    basis = torch.randn(32, 768)
    x = torch.tensor([[0, 3, 4, 0, 5, 6, 7, 8, 0]])
    q = torch.tensor([2])
    n = torch.tensor([9])
    with torch.no_grad():
        win = reader.encode(model, basis, x, n, q, 4, torch.tensor([2.0]))
        i, j, score = model.passage(basis[x[0, 4:-1]], basis[x[0, 1:3]])
    assert (int(win.start[0]), int(win.stop[0])) == (i, j)
    assert score == pytest.approx(float(win.score[0]), abs=2e-5)
    judge = reader.Judge().eval()
    assert reader.decide(judge(win.summary)) == 0
    with pytest.raises(ValueError):
        reader.decide(torch.tensor([[float("nan"), 1.0, 1.0]]))


def test_batch_identical_and_no_padded_cases():
    rows = np.zeros(2, dtype=TABLE)
    rows["q"][:, 0] = 3
    rows["q"][1, 1] = 5
    rows["x"][0, 0, :3] = [4, 4, 5]
    rows["x"][0, 1, :1] = [9]
    rows["x"][1, 0, :2] = [6, 3]
    x, n, q, m, ix, j = fit_data.batch(rows, np.array([1, 0]))
    assert x.tolist() == [
        [0, 3, 5, 0, 6, 3, 0, 0],
        [0, 3, 0, 4, 4, 5, 0, 0],
        [0, 3, 0, 9, 0, 0, 0, 0],
    ]
    assert n.tolist() == [7, 7, 5] and q.tolist() == [2, 1, 1]
    assert m == 3 and list(zip(ix, j)) == [(0, 0), (1, 0), (1, 1)]
    rows["y"] += 1
    assert (x == fit_data.batch(rows, np.array([1, 0]))[0]).all()
    assert fit_data.supervision("aBBC", "BB", 1, 3) == (1, 1, 1.0)
    assert fit_data.supervision("aBBC", "BB", 2, 4) == (0, 1, 0.5)
    assert fit_data.supervision("aBBC", "XBB", 1, 3) == (0, 0, 0.8)


def test_exclusions_and_order():
    query = "a" * 32 + "z"
    touched, info = reserve.touch({query, "b" * 32, "abc"}, ["zzz" + query[:-1], "abc"])
    assert touched == {query, "abc"} and info["shared"] == info["whole"] == 1
    keys = [1, 1, 2, 3]
    assert reader.overlap([4, 1, 2])(keys) == pytest.approx(5 / 16**0.26)
    assert reader.overlap([4, 1, 2])(keys) > reader.overlap([4, 1, 2])(keys[::-1])


def test_joint_threshold_and_sign():
    values = np.array([3.0, 2.0, 2.0, 1.0, 0.5])
    hit = np.array([1, 1, 0, 0, 0])
    assert fit.threshold(values, hit, 2)["selected"] == 4
    assert fit.threshold(values, hit, 5)["level"] is None
    assert fit.threshold(np.ones(len(hit)), hit, 1)["level"] is None
    assert reader.accepted(1, 1) and not reader.accepted(7, None)
    assert reader.accepted(-1, -2)
    assert abs(fit.lr(4, 100) - 0.001) < 1e-8 and 0 < fit.lr(99, 100) < 0.0001
