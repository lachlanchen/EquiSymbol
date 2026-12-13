import math
import pytest
import numpy as np
import torch
from radial import stream_concordance as m
from radial.stream_match_router import Router
from radial.stream_visual_match import CHANNELS
from research import train_stream_concordance as fit


def test_draws():
    rows = []
    for i in range(5):
        rows.append(
            dict(
                group="x",
                labels=[str(i), str((i + 2) % 5), "b", "b", None],
                base=list(range(i * 5, 5 + i * 5)),
                jitter=list(range(100 + i * 5, 105 + i * 5)),
                print=[300 + i, 300 + ((i + 2) % 5), None, None, None],
            )
        )
    data, report = fit.roster(rows, 8)
    assert report["class_counts"] == [256] * 3 and report["matched_image_collisions"] == 0
    assert np.all(data["requests"][..., 3] != data["pages"][..., None])
    assert all(report["donor_variants"])


def test_set_scoring():
    scores = torch.zeros(3, 4, requires_grad=True)
    live = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
    gold = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    a, b = m.objective(scores, live, gold)
    assert a.item() == pytest.approx(7 * math.log(2) / 3)
    assert b.item() == pytest.approx(math.log(20) / 3)
    (a + b).backward()
    assert torch.equal(scores.grad < 0, gold & live) and torch.equal(scores.grad == 0, ~live)


def test_equivariance():
    torch.manual_seed(4)
    x = torch.randn(11, CHANNELS)
    y = m.spatial(torch.randint(0, 256, (11, 2, 48, 48), dtype=torch.uint8))
    kin = torch.arange(5).expand(2, -1)
    q = torch.tensor([[6, 4, 3], [8, 6, 0]])
    perm = torch.tensor([1, 3, 4, 0, 2])
    models = {a: m.Matcher(a) for a in m.LEARNED}
    gate = Router()

    def use(k):
        return m.compare(x[q], x[k], q[..., None] == k[:, None], y[q], y[k], models, gate)

    scores = use(kin)
    restored = use(kin[:, perm])
    assert set(scores) == set(m.SCORED)
    assert all(
        scores[a].shape == (2, 3, 5) and torch.allclose(scores[a][..., perm], restored[a], atol=1e-6)
        for a in scores
    )
    assert scores["spatial"][0, 2, 3].item() == pytest.approx(1)
    assert all(torch.isfinite(v).all() for v in use(kin[:, :1]).values())
    inp = torch.stack([scores[k] for k in m.LEARNED])
    torch.autograd.backward(inp.sum())
    assert all(torch.isfinite(p.grad).all() for v in models.values() for p in v.parameters())


def test_field_and_mask():
    x = torch.randn(1, 2, 7, m.LOCAL).clamp(-1, 1)
    mask = torch.ones(x.shape[:3], dtype=torch.bool)
    mask[..., 4:] = False
    lhs = m.context(x, mask)
    assert torch.allclose(lhs[:, :, :4], m.context(x[:, :, :4], mask[:, :, :4]), atol=2e-6)
    a = torch.randn(2, 129)
    a[0, 0:4] = torch.tensor([0.0, 1e-44, -1e38, 1.0000001])
    assert torch.equal(m.through_field(a), a)
    with pytest.raises(ValueError):
        m.through_field(a.double())


def test_threshold_intersection_with_impossible_and_empty():
    from research.emit_stream_concordance import threshold

    records = [
        ("absent", [], np.array([2, 1])),
        ("absent", [], None),
        ("unique", [0], np.array([5, 3])),
        ("many", [0, 2], np.array([6, 3, 5])),
        ("many", [0, 1], np.array([2, 2, 2])),
        ("many", [1, None], np.array([0, 0])),
    ]
    result = threshold(records)
    assert result["rule"] == 5
    assert result["utility"] / result["scale"] == pytest.approx((0.5 + 1 + 1 / 3) / 3)
    assert threshold([(k, g, None) for k, g, s in records])["rule"] is None


def test_empty_and_occurrences():
    from radial.stream_folio_search import scores_for_page, exact_addresses

    gate = Router()
    x = torch.randn(3, CHANNELS)
    y = m.spatial(torch.randint(0, 256, (3, 2, 48, 48), dtype=torch.uint8))
    for array in ([], [1, 1, 1]):
        ss = scores_for_page(x, y, array, [1, 2], {"local": m.Matcher("local")}, gate)
        for term in ss.values():
            assert term.shape == (2, len(array))
        trial = {k: a[0] for k, a in ss.items()}
        assert exact_addresses(trial, "one", {}) == ([0] if array else [])
        assert exact_addresses(trial, "local", {"local": -99}) == list(range(len(array)))
        assert exact_addresses(trial, "local", {"local": None}) == []


def test_grade_is_set_in_folio_order():
    from research.score_stream_concordance import mark, combine

    absent = mark([], {"positions": []})
    missing = mark([], None)
    partial = mark([0, 1, None, 8], {"positions": [0, 1, 2, 8]})
    assert absent["exact"] and not missing["exact"] and not partial["exact"]
    summary = combine([absent, missing, partial])
    assert summary["correct"] == 3 and summary["missing"] == 1 and summary["f1"] == 0.75
