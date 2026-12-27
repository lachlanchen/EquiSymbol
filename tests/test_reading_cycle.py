"""A position artifact, a genuine content effect, and their visual carriers."""

import numpy as np
import pytest
from research.reading_cycle import inversion as inv, teacher, reserve
from equisymbol.branches import forms


def test_random_locations_and_offset():
    r = np.random.default_rng(615)
    u = r.normal(size=(250, 4))
    b = r.normal(size=(250, 4)) * 10
    x = u + b + r.normal(size=(250, 1))
    y = np.roll(u, 1, axis=1) + b + r.normal(size=(250, 1))
    t = inv.infer(x, y)
    np.testing.assert_allclose(t["cycle"], inv.center(u), atol=2e-14)
    loc = inv.bias(x, y, t["cycle"])
    np.testing.assert_allclose(loc, inv.center(b), atol=2e-14)
    np.testing.assert_allclose(
        t["cycle"][:, ::-1] + loc, inv.center(u[:, ::-1] + b), atol=2e-14
    )
    assert abs(t["mean"] - t["cycle"]).max() > 10


def test_interaction_error_is_sharp():
    # Four independent increments in the observed difference, no centering needed.
    t = inv.infer([1, -1, -1, 1], [0] * 4)
    np.testing.assert_array_equal(t["cycle"], [1, 0, -1, 0])
    import itertools

    cases = list(itertools.product([-1, 1], repeat=4))
    assert np.max(np.abs(inv.infer(cases, np.zeros_like(cases))["cycle"])) == 1
    with pytest.raises(ValueError):
        inv.infer([0] * 3, [0] * 4)
    with pytest.raises(ValueError):
        inv.infer([np.nan] * 4, [0] * 4)


def test_images_are_original_ink():
    p = ["本市只在节日开放公园。", "何时开放？", "节日", "每天", "周三", "冬天"]
    ink = []
    for r in teacher.ORDERS:
        im = teacher.render(p, r)
        assert im.width == 1088
        check, bands = forms.print_page(p[:2] + [p[2 + j] for j in r])
        image = np.array(im)[:, :, 0]
        np.testing.assert_array_equal(image[:, 64:], check)
        assert (image[: bands[2][0], :64] == 255).all()
        for j, (top, _) in enumerate(bands[2:]):
            np.testing.assert_array_equal(
                image[top : top + 32, :32], forms.stencil("ABCD"[j], 0)
            )
        ink.append(im.tobytes())
    assert len(set(ink)) == 3


def test_tied_ranks_and_gate():
    v = inv.estimate(np.zeros((8, 4)), [0, 1, 2, 3] * 2)
    assert v["hits"] == 2 and v["ties"] == 8 and v["rank"] == 2.5
    p = dict(mean=dict(hits=76, n=256), cycle=dict(hits=76, n=256))
    assert not inv.eligible(p, 10.0)
    p["cycle"]["hits"] = 77
    assert inv.eligible(p, 3.25 * 3600)
    assert not inv.eligible(p, 3.25 * 3600 + 1)


def test_short_passage_and_run():
    full = {"old", "s" * 64 + "x"}
    p, q, windows = reserve.index([("old", "why"), ("s" * 64 + "z", "what")], full)
    assert "old" in p and "why" in q and windows == {"s" * 64}


def test_unseen_rendering():
    u, b = np.array([2, 5, 4, -1]), np.array([0, 3, 7, 9])
    x = u + b
    y = np.roll(u, 1) + b
    z = u[::-1] + b
    data = [dict(sheets=[dict(scores=w) for w in (x, y, z)])]
    t = inv.measure(data, [1], True)
    assert t["cycle"]["third"]["mae"] == 0
    assert t["mean"]["third"]["mae"] > 0
