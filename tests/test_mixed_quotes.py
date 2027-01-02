"""Decision and image tests independent of trained state or assessment material."""

from io import BytesIO
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from PIL import Image
from equisymbol.mixed_quotes.choice import Weight, contrast, choose
from equisymbol.mixed_quotes import script
from research.mixed_quotes import course, fit, learn, observe, print_pages


def test_choice():
    assert choose([])["index"] is None
    assert choose([-2, 0])["index"] is None
    assert choose([10, 11, 11])["index"] == 1
    assert choose([1000, -1])["probability"] == 1.0
    np.testing.assert_allclose(choose([0, 0])["distribution"], [1 / 3] * 3)
    for x in ([float("nan")], [np.inf], [[0]]):
        with pytest.raises(ValueError):
            choose(x)


def test_prompts_and_prefix():
    features = np.random.default_rng(111).normal(size=(5, 2, 2, 7))
    features[:, 1, 0] = features[:, 0, 0]
    pairs = [
        dict(positions=[1, 9], targets=[2, 0]),
        dict(positions=[2, 3, 4], targets=[0, 1]),
    ]
    for policy in ("before", "after", "change"):
        groups, y = fit.stack(pairs, features, policy)
        assert [len(a) for a in groups] == [2, 2, 3, 3]
        assert y == [2, 0, 0, 1]
        if policy == "before":
            for i in (0, 2):
                assert np.array_equal(groups[i], groups[i + 1])
        else:
            assert not np.array_equal(groups[0], groups[1])
    with pytest.raises(ValueError):
        contrast(features, "before")
    with pytest.raises(ValueError):
        contrast(features[:, 0].transpose(1, 0, 2), "other")


def test_logit_shift_and_gradient():
    # Two equal candidates start with the same relative strengths on both pages.
    # Moving both above or both below zero changes their probability of being used.
    assert choose([-1.0, -1.0])["index"] is None and choose([1.0, 1.0])["index"] == 0
    rng = np.random.default_rng(2507)
    data = [rng.normal(size=(n, 6)) for n in (1, 2, 8, 3)]
    target = [0, 1, 8, 0]
    obj = learn.Fit(data, target)
    w = rng.normal(size=7)
    loss, grad = obj.objective(w)
    probes = np.eye(7) * 1e-6
    num = np.array(
        [(obj.objective(w + t)[0] - obj.objective(w - t)[0]) / 2e-6 for t in probes]
    )
    np.testing.assert_allclose(num, grad, atol=1e-8)
    state = Weight(obj.mean, obj.scale, w)
    logs = [
        -np.log(choose(state.raw(x))["distribution"][j])
        for x, j in zip(data, target, strict=True)
    ]
    assert loss == pytest.approx(np.mean(logs) + obj.penalty * np.linalg.norm(w) ** 2)
    q, r = obj.fit()
    assert r["converged"] and r["maximum_excess"] < 1e-8
    assert obj.objective(q.w)[0] < np.log(4)
    with pytest.raises(ValueError):
        learn.Fit(data, [1, 2, 9, 3])


def test_persistence(tmp_path):
    state = Weight(np.zeros(1), np.ones(1), np.array([1.0, 0.0]))
    with BytesIO() as f:
        state.save(f)
        buf = f.getvalue()
    (tmp_path / "id").write_bytes(buf)
    response = Weight.load(tmp_path / "id", sha256(buf).hexdigest())
    assert response.decision(np.array([[[1]], [[0]]]))["index"] is None
    with pytest.raises(ValueError):
        Weight.load(tmp_path / "id", "incorrect")
    with pytest.raises(ValueError):
        Weight(np.zeros(1), np.zeros(1), np.zeros(2))


def test_page_profile_uses_shapes():
    x = np.full((50, 96), 255, dtype=np.uint8)
    assert not script.features(Image.fromarray(x)).any()
    x[10:24, 5:50:6] = 0
    a = script.features(Image.fromarray(x))
    assert a.shape == (script.N,) and np.isfinite(a).all()
    x[10:24, 4:50:6] = 0
    assert not np.array_equal(a, script.features(Image.fromarray(x)))


def test_interleave_preserves_answer():
    with patch.object(
        course,
        "literal",
        lambda t: SimpleNamespace(reading=SimpleNamespace(cells=tuple(t))),
    ), patch.object(course, "Folio", tuple), patch.object(
        course, "PairedStrip", lambda a, b: a
    ):
        for omitted, want, where in [
            (0, "abc YgZjk", [4, 6]),
            (1, "aX efgZjk", [1, 6]),
            (2, "aX Yghijk", [1, 3]),
        ]:
            tape, pos, table = course.interleave(
                "abc efghijk", [(1, 3), (4, 6), (7, 9)], "XYZ", omitted
            )
            assert (
                "".join(tape) == want and pos == where and list(table.values()) == pos
            )
    assert course.placement("a") == int(sha256(b"30270517/a").hexdigest()[:8], 16) % 2


def test_bound_implementations():
    assert len(observe.CODE) > len(course.CODE) > len(print_pages.CODE) > 0
    assert all(course.s.Path(t).is_file() for t in observe.CODE)
