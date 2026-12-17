"""Band address, optical equivalence and isolation under adversarial edge ink."""

import numpy as np
import pytest
import torch
from equisymbol.ribbon import Ribbon, dimensions, weave
from equisymbol.visual_features import Camera
from equisymbol.visual_moments import Bands


@pytest.fixture(scope="module")
def reader():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(632)
        net = Camera().eval().requires_grad_(False)
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean.uniform_(-0.5, 0.5)
                layer.bias.uniform_(-0.3, 0.3)
        return Ribbon(Bands(net, "cpu"), capture=False)


@pytest.mark.parametrize("n,w", [(1, 2), (2, 18), (3, 342), (7, 144), (15, 252), (64, 104)])
def test_addresses_and_replay(reader, n, w):
    a = np.random.default_rng(w).integers(256, size=(n, 32, w), dtype="u1")
    a[:, :, -1] = 255
    m, d, length, budget = dimensions(a)
    assert n == m and length <= budget and length == n * d
    v = np.ones(32 * budget + budget // 2, "u1")
    weave(v, a, d, length, budget)
    image = v[: 32 * budget].reshape(32, budget)
    mask = v[32 * budget :]
    for j in range(n):
        np.testing.assert_array_equal(image[:, d * j : d * j + w], a[j])
        assert not image[:, d * j + w : d * (j + 1)].any()
        assert mask[d * j // 2 : (d * j + w) // 2].all() and not mask[(d * j + w) // 2]
    assert not image[:, length:].any() and not mask[length // 2 :].any()
    for p, q in zip(reader(a), reader.detector(a), strict=True):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=4e-6)


def test_mutate_band_no_crosstalk(reader):
    a = np.ones((7, 32, 48), dtype="u1") * 210
    unperturbed = reader(a)
    a[3] = 0
    for p, q in zip(unperturbed, reader(a), strict=True):
        assert torch.equal(p[:3], q[:3]) and torch.equal(p[4:], q[4:])
        assert not torch.equal(p[3], q[3])


def test_failure_cases(reader):
    with pytest.raises(ValueError):
        Ribbon(reader.detector, capture=True)
    for shape in [(1, 32, 3), (1, 32, 0), (12, 1, 2), (65, 32, 12), (1, 32, 32770), (0, 32, 2)]:
        with pytest.raises(ValueError):
            reader(np.empty(shape, dtype="u1"))
    with pytest.raises(ValueError):
        reader(np.empty((3, 32, 16), dtype="f4"))


def test_strict_model_shape():
    reader = Bands(Camera().eval().requires_grad_(False), "cpu")
    reader.body[1][0].stride = (2, 2)
    with pytest.raises(ValueError):
        Ribbon(reader, capture=False)


@pytest.mark.parametrize("q", [1, 23, 128])
def test_address_bridge(q):
    from equisymbol.ribbon import address

    x = np.empty(128 + 192, dtype="i4")
    cuts = np.array([[0, 0, 0], [0, 4, 1], [1, 4, 0], [2, 12, 1]], dtype="i4")
    ix = np.arange(q, dtype="i4") * 16
    address(x, cuts, 28, ix)
    assert x[:4].tolist() == [1, -5, 19, -41]
    assert not x[4:192].any()
    assert not x[192 + q :].any()
    np.testing.assert_array_equal(x[192 : 192 + q], ix)


def test_speed_cannot_override_transfer():
    from research.ribbon.bench import summarize, views

    calls = [
        dict(identical=True, changed=[], score_equal=True, score_error=0, failed=False)
        for _ in range(4096)
    ]
    prior = {
        "decision": {
            "total": 123,
            "weight_ratio": 102.0,
            "views": {
                k: dict(image_gain=True, physical_floor=0, combined_floor=0, spelling_floor=0)
                for k in views
            },
        },
        "timing": {"qwen-" + k: {"full": {"median_seconds": 1, "median_ms": 7}} for k in views},
    }
    times = [
        dict(view=k, method=m, ns=n, sweep=i, same=True, identical=True)
        for k in views
        for i in range(3)
        for m, n in (("flow", 20000), ("ribbon", 10000))
        for _ in range(128)
    ]
    good = summarize(calls, times, prior, True)["decision"]
    assert good["deploy"] and good["matched_100x"]
    prior["decision"]["views"][views[0]]["combined_floor"] = -0.031
    fail = summarize(calls, times, prior, True)["decision"]
    assert fail["deploy"] and not fail["matched_100x"]
    calls[0] = dict(calls[0], identical=False, changed=["evidence"])
    fail = summarize(calls, times, prior, True)["decision"]
    assert not fail["deploy"] and not fail["eligible"]
    trials = times[:-1] + [dict(times[-1], same=False)]
    assert not summarize(calls, trials, prior, True)["decision"]["repeatable"]
    assert not summarize(calls, times, prior, False)["decision"]["eligible"]
