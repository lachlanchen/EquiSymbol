"""Physical orientation properties independent of the book and trained weights."""

import numpy as np
import pytest
import torch
from radial.ilm import point, orient
from research import prepare_ilm_role as training, train_ilm_role as fit


def test_position_guard():
    for x in [[1, 2], [-2, -2], [-2, 9], [0, -2]]:
        for z in (0.0, -0.2, 0.9):
            a = orient.Order(tuple(x), None if -2 in x else z)
            assert sorted(a.positions) == sorted(x)
            assert a.flip == (-2 not in x and z < 0)
    for pos, sim in [((-2, 9), 0.4), ((-1, 2), 0.1), ((0, 0), float("nan")), ((9, 7), None)]:
        with pytest.raises((ArithmeticError, ValueError)):
            orient.Order(pos, sim)


def test_mean_blank_and_swap():
    torch.manual_seed(55)
    model = orient.Orient(point.Visual(), orient.Compass())
    x = torch.randint(255, (12, 268), dtype=torch.uint8)
    x[1, :256] = 0
    h, v = orient.features(model.visual, x)
    torch.testing.assert_close(orient.mean_at(h, v, 1), h[0].double())
    assert orient.mean_at(h, v, 32).eq(0).all()
    f = model.apply(x, x, (0, 64))
    g = model.apply(x, x, (64, 0))
    assert abs(f.agreement) > 1e-5 and f.agreement == -g.agreement
    assert f.positions == g.positions
    a = model.apply(x, x, (0, -2))
    assert a.positions == (0, -2) and a.agreement is None
    with pytest.raises(ValueError):
        model.apply(x, x, (0, 1152))


def test_ordered_prediction_and_padding():
    torch.manual_seed(77)
    c = orient.Compass().eval()
    assert sum(p.numel() for p in c.parameters()) < 80000
    x = torch.randn(1, 15, 64)
    a = c(x[:, :10], torch.tensor([10]))
    b = c(x, torch.tensor([10]))
    u = c(x[:, :10].flip(1), torch.tensor([10]))
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, u)
    mixed = c(torch.cat([x, x.flip(1)], 0), torch.tensor([10, 15]))
    torch.testing.assert_close(mixed[0], a[0])
    torch.testing.assert_close(mixed[1], c(x.flip(1), torch.tensor([15]))[0])


def test_scale_symmetry_ridge_and_degenerate():
    raw = torch.tensor(np.random.default_rng(1).normal(size=(15, 64)))
    raw[2] = 0
    m = orient.transform(raw)
    g = raw.T @ raw / len(raw)
    eye = torch.eye(64, dtype=g.dtype)
    torch.testing.assert_close(m @ (g + eye * g.diag().mean() * 0.01) @ m, eye)
    v = orient.target(raw, m)
    assert v[2].eq(0).all()
    torch.testing.assert_close(v, -orient.target(-raw, m))
    with pytest.raises(ValueError):
        orient.transform(0 * raw)


def test_multi_address_and_damaged_answer():
    x = np.array([2, 3, 2, 3, 5])
    assert training.first(x, [1, 193]).tolist() == [2, 3]
    for a in [[0, 96], [0, 5], [-1], []]:
        with pytest.raises(ValueError):
            training.first(x, a)


def test_matched_and_moved_are_paired_but_deranged():
    x = np.arange(1337) % 4
    seed = 606311
    ix = fit.permutation(x, seed)
    assert np.array_equal(ix, fit.permutation(x, seed))
    assert np.array_equal(x, x[ix])
    assert np.array_equal(np.flatnonzero(x == 3), np.flatnonzero(ix == np.arange(len(x))))
    assert np.array_equal(np.sort(ix), np.arange(len(x)))
    z = x + 10
    blocks = list(fit.order(z, seed))
    assert len(blocks) == 12 and all(len(b) == 6 for b in blocks)
    assert fit.schedule(z, seed)["questions"] == len(z) * 12
    assert fit.schedule(z, seed) != fit.schedule(z, seed + 1)


def test_components_resample_people_and_keep_seed_pairs():
    from research import score_ilm_role as grade

    draws = grade.bootstrap(["a", "a", "b"], 606314)
    assert (draws[:, 0] == draws[:, 1]).all()
    assert (draws[:, 0] + draws[:, 2] == 2).all()
    raw = np.zeros((3, 1, 7), np.int8)
    raw[:2, 0, 1::2] = 1
    raw[0, 0, 2::2] = 1
    contrast = grade.compare(raw, draws)
    assert contrast["contrasts"]["reader"]["delta"] == 2 / 3
    assert contrast["contrasts"]["association"]["delta"] == 1 / 3
    words = grade.wording_weights(606314)
    assert np.all(words[:, :6].sum(1) == 6) and np.all(words[:, 6:].sum(1) == 6)
