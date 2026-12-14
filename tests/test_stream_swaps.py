"""Exchanging two anonymous drawings without leaking a training answer."""

import numpy as np
from research import reserve_stream_swaps as data


def test_print_pair():
    page = [1, 2, 2, 3, 4, 1, 5]
    b = [8, 5, 5, 9, 7, 8, 6]
    a = ([1, 10], page, 1, 2)
    assert data.packet(a, ([9, 12], b, 4, 1)) == ([1, 10], [3, 12], page, 1, 2, 4, 1)
    assert data.packet(a, ([8, 10], b, 4, 1)) == "same"
    assert data.packet(a, ([9, 3], b, 4, 1)) == "collision"
    assert data.packet(a, ([9, 12], b, 2, 1)) == "intersect"
    assert data.packet(a, ([9, 12], b, 0, 1)) == "stated"
    assert data.packet(a, ([9, 5, 5], b, 4, 1)) == "stated"
    assert data.packet(a, ([9, 12], b[:-1] + [8], 4, 1)) == "shape"
    assert data.packet(a, ([9, 12], b[:2] + [6] + b[3:], 4, 1)) == "shape"


def test_palette():
    images = np.zeros((6, 256), "u1")
    images[:, 0] = [0, 1, 2, 2, 3, 4]
    bank = (images[[0, 1]].astype("f") / 255).astype("f2")
    keep, report = data.unique(images, [bank])
    assert list(keep) == [4, 5]
    assert report == dict(total=6, distinct=5, printed=2, repeated=1, blank=1, available=2)


def test_substitutions_cover_order_and_boundaries():
    from research import prepare_stream_swaps as plan
    import pytest

    rng = np.random.default_rng(15)
    page = list(range(1, 10))
    for other in (False, True):
        locs = (6, 2, 0, 3) if other else (0, 3, 6, 2)

        def run(k):
            return plan.views(page, *locs, k, 17, 20, {4, 9}, rng)

        new, rev, x, y = run("whole")
        assert (x, y) == (((4, 1), (0, 1)) if other else ((0, 1), (4, 1)))
        assert (new, rev) == (
            ([20, 4, 5, 6, 17, 9], [17, 4, 5, 6, 20, 9])
            if other
            else ([17, 4, 5, 6, 20, 9], [20, 4, 5, 6, 17, 9])
        )
        for k in ["initial", "single", "outside", "clean"]:
            new, rev, x, y = run(k)
            assert (*x, *y) == locs
            delta = set(np.where(np.array(new) != rev)[0])
            if k == "initial":
                assert delta == {0, 6}
            if k == "single":
                assert delta in ({0}, {6})
            if k == "outside":
                assert delta == {4, 5}
            if k == "clean":
                assert new == rev == page
    with pytest.raises(ValueError):
        plan.views(page, 1, 3, 3, 1, "whole", 17, 20, set(), rng)
    with pytest.raises(ValueError):
        plan.views(page, 1, 3, 4, 1, "single", 1, 20, set(), rng)
    assert page == list(range(1, 10))


def test_order_and_menu_repeated_positions():
    from io import BytesIO
    from research import prepare_stream_swaps as plan

    _, order, codes = plan.schedule(8, 5, 3, 11)
    assert np.array_equal(order, plan.schedule(8, 5, 3, 11)[1])
    assert (codes[:, :, 1] != codes[:, :, 0]).all()
    for start, k, lo in ((0, 5, 0), (2, 3, 5)):
        stream = order[:, start : start + 2].reshape(-1)
        assert all(
            sorted(stream[x : x + k]) == list(range(lo, lo + k))
            for x in range(0, len(stream) - k + 1, k)
        )
    ink, layout = BytesIO(), BytesIO()
    sheets = plan.Sheets(ink, layout)
    rows = sheets.push([2], [1, 4], [9, 2, 8], [8, 2, 9], (0, 1), (2, 1))
    assert rows == [[1, 3, 0, 96, 0], [2, 3, 4, 384, 0], [1, 3, 0, 96, 1], [2, 3, 4, 384, 1]]
    assert len(layout.getvalue()) == 9 * 18
    assert np.frombuffer(ink.getvalue(), "<i4").reshape(-1, 2)[:, 1].tolist() == [
        2,
        8,
        2,
        9,
        1,
        4,
        8,
        2,
        9,
    ]


def test_grouped_gradient_mass_and_greedy():
    from radial.stream_exchange_risk import risk
    import torch
    import pytest

    p = torch.tensor([0.51, 0.72, 0.99, 0.64, 0.44, 0.45, 0.97, 0.33])
    logits = torch.stack((p, (1 - p) / 2, (1 - p) / 2), -1).log().requires_grad_()
    y = torch.zeros(8, dtype=torch.long)
    ordinary, _ = risk(logits, y, "mean")
    assert torch.allclose(ordinary, -p.log().mean())
    loss, counts = risk(logits, y, "worst")
    assert torch.allclose(loss, -(p[:4].log().mean() + p[4:].min().log()) / 2)
    assert counts[2:7].tolist() == [7, 1, 0, 1, 0]
    assert counts[7].item() == pytest.approx(0.84)
    loss.backward()
    assert torch.allclose(logits.grad[:, 0], (p - 1) * torch.tensor([0.125] * 4 + [0.0] * 3 + [0.5]))
    with pytest.raises(ValueError):
        risk(logits, y, "model")
    with pytest.raises(RuntimeError):
        risk(logits, torch.arange(8), "worst")


def test_exact_ties_and_invalid_band():
    import math
    import torch
    from radial.stream_exchange_risk import risk

    scores = torch.tensor([[2.0, -math.inf, 2.0]] * 8, requires_grad=True)
    y = torch.tensor([0, 2, 0, 2, 0, 2, 0, 2])
    loss, report = risk(scores, y, "worst")
    assert torch.isfinite(loss)
    assert report[2:7].tolist() == [4, 0, 0, 0, 0]
    loss.backward()
    assert (scores.grad[:, 1] == 0).all()
    assert (scores.grad[:, 0].abs() == 0.0625).all()


def test_sharp_coupling_preserves_all_categorical_outcomes():
    from collections import Counter
    from itertools import product

    for f in product(range(1, 5), repeat=4):
        laws = [[0] * (4 - x) + [1] * x + [2, 3] for x in f]
        common = [sorted(row, key=lambda x: x != 1) for row in laws]
        assert all(Counter(x) == Counter(y) for x, y in zip(laws, common))
        assert sum(all(x == 1 for x in col) for col in zip(*common)) == min(f)


def test_compatible_historical_trials_and_offsets():
    from research import emit_stream_swaps as emit, grade_stream_swaps as grade

    def case(view="typed", length=10):
        return dict(
            section="transfer" if view == "original" else "primary", sizes=[70, length], view=view
        )

    assert len(emit.scheduled(case())) == 3
    assert len(emit.scheduled(case("mixed"))) == 6
    assert not emit.scheduled(case("original", 891))
    assert len(emit.scheduled(case("original", 890))) == 3
    x = case()
    base = x | dict(arms={"shift": 1}, scores={"shift": 2})
    updates = x | dict(arms=dict(worst=3), scores=dict(worst=4))
    groups, offsets = grade.joined([updates | dict(arms={a: 3 for a in emit.fit.ARMS})], [base])
    assert groups["primary"][0]["arms"]["shift"] == 1
    assert list(offsets.values()) == [3840] * 4


def test_known_address_not_the_best_answer():
    from research import grade_stream_swaps as grade
    import pytest

    x = np.full((2, 96), -np.inf, dtype="<f4")
    x[0, :2] = np.log([0.3, 0.5])
    x[1, 0] = np.log(0.2)
    assert np.exp(grade.logpost(x.tobytes(), 2, 1)) == pytest.approx(0.2)
    a = grade.compare([1, 1, 0, 0], [0, 1, 1, 0])
    assert a["wins"] == a["losses"] == 1 and a["lower"] < 0 < a["upper"]
    assert grade.compare([1, 1], [0, 0])["lower"] == 1
    with pytest.raises(ValueError):
        grade.compare([], [1])
