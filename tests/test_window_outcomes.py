import numpy as np
import pytest

from equisymbol import window_reader as plan
from research.reading_windows import outcomes as o
from research.reading_windows import seal


def test_sealed_view_law_before_and_after_threshold():
    n = 2300
    q = 80
    views = plan.windows(n, q)
    records = [
        ((q + v.first - v.origin) * 96 + 2, -2.0, i * 0.3, 2.0 - i, 1.0 + i)
        for i, v in enumerate(views)
    ]
    cut = [-2.0, -0.3]
    result = seal.accepted(n, q, records, "joint", cut)
    page = plan.combine(views, q, records)
    assert result["channel"] == 0 and result["best"] == page.view
    assert result["left"] == page.left and result["right"] == page.right
    assert result["probability"] == pytest.approx(page.probability)
    assert result["probability_empty"] == pytest.approx(page.empty)
    assert result["released"] == page.accepted(cut)
    records[-1] = (q * 96, *records[-1][1:])
    with pytest.raises(AssertionError):
        seal.accepted(n, q, records, "local", cut)


def test_prior_window_ranking_uses_active_language_margin():
    cuts = [dict(threshold=-1.0), dict(threshold=1.0)]
    rows = [[0, 1, 0.35, 7, 8, 7, 6, 1], [802, 804, 0.45, 4, 6, 3, 3, 7]]
    result = seal.accepted(1524, 80, rows, "frozen", cuts)
    assert result["released"] and result["best"] == 0 and result["rank"] == 0.0
    rows[0][3] = 5
    result = seal.accepted(1524, 80, rows, "frozen", cuts)
    assert result["best"] == 1 and result["rank"] == 1.0 and result["released"]
    assert result["probability_empty"] is None


@pytest.mark.parametrize(
    "text,stop,valid,declined,exact",
    [
        ("?", "end", True, True, False),
        ("?", "cap", False, False, False),
        ("？", "end", True, False, False),
        (" A B", "end", True, False, True),
        ("AB", "cap", True, False, False),
    ],
)
def test_quotation_boundaries(text, stop, valid, declined, exact):
    record = dict(valid=valid, stop=stop, text=text)
    x = o.result(
        "general", dict(record=record, elapsed=0.6, failure=None), "ABC", [(0, 2)], None
    )
    assert (x["declined"], x["exact"]) == (declined, exact)


def test_both_questions_are_one_draw_and_cannot_hide_costs():
    rows = []
    for i in range(7):
        for absent in (False, True):
            obs = {}
            for k in o.NAMES:
                good = k == "joint" or i < 3
                release = not absent or not good
                match = not absent and good
                obs[k] = dict(
                    failure=False,
                    ok=True,
                    cap=False,
                    offered=release,
                    declined=not release,
                    exact=match,
                    location=match,
                    seconds=2 if k == "general" else 0.01,
                    windows=2,
                )
            rows.append(
                dict(
                    language="en",
                    view="clean",
                    absent=absent,
                    nominal=2,
                    group=str(i),
                    readings=obs,
                )
            )
    d = o.report(rows)
    assert d["methods"]["local"]["balanced"]["value"] == 3 / 7
    assert d["methods"]["joint"]["totals"]["pairs"] == 7
    assert d["paired"]["joint-general"]["speed"]["interval"] == pytest.approx(
        [200, 200]
    )
    assert o.speedgate(d["paired"]["joint-general"])
    assert (
        d["paired"]["joint-frozen"]["balanced"]["interval"]
        == d["paired"]["joint-frozen"]["joint"]["interval"]
    )
    assert o.passes(d["methods"]["joint"])
    assert not o.passes(d["methods"]["local"])
    assert np.array_equal(o.draws(7).sum(1), np.full(10001, 7))


def test_missed_camera_is_never_a_correct_veto():
    for name in ("general", "joint"):
        value = o.result(name, dict(elapsed=1, failure="bad"), "abc", [], None)
        assert not value["ok"] and not value["offered"] and not value["declined"]
