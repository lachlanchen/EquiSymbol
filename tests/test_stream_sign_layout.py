"""Tests for the printed contact and page training intervention."""

import numpy as np
from PIL import Image
import pytest
import torch
from research import reserve_stream_sign_layout as plan, train_stream_sign_layout as fit


def test_different_partner_and_never_cross_the_split():
    links = np.asarray([[k, 100 * k + i, i % 2] for k in range(4) for i in range(9)], dtype="<u4")
    choices = plan.partners(links)
    assert np.array_equal(choices, plan.partners(links))
    assert (choices[0] != choices[1]).all()
    for v in choices:
        assert (v != np.arange(len(links))).all()
        assert np.array_equal(links[:, ::2], links[v][:, ::2])
        assert len(np.unique(v)) == len(links)


def test_native_pair_camera_matches_front_end():
    rng = np.random.default_rng(18)
    a, b = [(rng.random((32, 32)) > 0.33).astype("u1") * 255 for _ in range(2)]
    u, v = [Image.fromarray(p).convert("RGBA") for p in (a, b)]
    ex = dict(plan.views(u, v))
    for i, label in enumerate(plan.STYLES):
        p, r = plan.pair(a, b, i % 2 == 1, i >= 2)
        q, s = plan.project(ex[label])
        assert s == r and np.array_equal(p, q)


def test_original_and_alternating_layout_assignment():
    x = torch.randperm(200)
    layouts = torch.stack([fit.choose(j, x) for j in range(4)])
    assert torch.equal(torch.sort(layouts, dim=0).values, torch.arange(4)[:, None].expand(-1, len(x)))
    assert (layouts[:-1] % 2 != layouts[1:] % 2).all()


def test_balance_despite_extra_pages():
    v = torch.zeros(17, requires_grad=True)
    fit.loss_per_side(v, 8).backward()
    torch.testing.assert_close(-v.grad[:8].sum(), v.grad[8:].sum())
    with pytest.raises(ValueError):
        fit.loss_per_side(v, 0)


def test_calibration_has_strict_cutoff_for_all_negatives():
    x = fit.report(np.full(50, 1.0), np.zeros((4, 50)), np.r_[np.zeros(9), 0.81, 0.82, 0.90, 0.94])
    assert x["threshold"] == 0.82 and x["false_pages"] == 2 and x["single_hits"] == 50
    assert x["false_pairs"] == [0] * 4
    with pytest.raises(ValueError):
        fit.report(np.zeros(20), np.zeros((4, 19)), np.ones(5))


def test_four_print_layouts():
    rng = np.random.default_rng(99)
    for v in range(4):
        img, f = plan.typeset(
            "野火燒不盡，春風吹又生。书页 A real printed sentence preceded by another.", v, rng
        )
        assert img.getextrema() == (0, 255)
        if v == 0:
            assert f["across"] == f["visible"]


def test_paired_errors_and_bookkeeping():
    from research import grade_stream_sign_layout as grade

    records = []
    for k in plan.sign.HISTORY:
        for n in range(128):
            for v in [
                "first",
                "second",
                "horizontal",
                "vertical",
                "square",
                "steep",
                "changed0",
                "changed1",
            ]:
                single = v in {"first", "second", "changed0", "changed1"}
                former = single or v == "vertical" and n % 2 == 0
                gates = dict(current=single, former=former, eight=single, half=single)
                records.append(
                    dict(
                        kind="additional",
                        id=len(records),
                        group=k,
                        index=n,
                        view=v,
                        gates=gates,
                        single=single,
                    )
                )
    checks, diff = grade.new_check(records)
    assert all(checks.values()) and diff["mean"] == 0.25 and diff["lower_upper"][0] > 0
    counts, first = grade.stats(records)
    name = "additional/" + plan.sign.HISTORY[0] + "/vertical"
    assert counts[name]["paired"] == dict(gain=64, loss=0)
    assert first[name + "/former"] == 3
    for row in records:
        row["gates"]["current"] = row["gates"]["former"]
    checks, diff = grade.new_check(records)
    assert not checks["reduction"] and not checks[plan.sign.HISTORY[0] + "_vertical"]
    assert diff["lower_upper"] == [0, 0]
