"""Unequal question counts, singleton images, repeated and moved crops, saturation."""

from copy import deepcopy
import pytest

from research.matched_gaze import judge, recount as r
from research.optimal_view import judge as before


def value(x):
    return dict(
        anls=x, exact=x == 1, stop=True, literal=x == 1, empty=False, invalid=False
    )


def ledgers():
    density, matched = [], []
    for j, p in enumerate((2, 0, 1, 2, 1, 2, 2)):
        a, b = (1, 0.6) if j in (0, 2) else ((0.58, 1) if j == 3 else (0, 0))
        own = value(a)
        swap = value(b)
        addr = [1, 0, 0, 0, 1, 0, 0][j]
        given = [0, 0, 1, 1, 0, 0, 0][j]
        assert addr != given or a == b
        x = dict(own=own, swap=swap, box=[addr], given=[given], changed=a != b)
        q = dict(own=own, swap=own, box=[1], given=[1], changed=False)
        matched.append(dict(picture=str(p), arms=dict(field=x, variable=q)))
        vals = {
            name: value(0.8 if (j + i) % 2 else 1)
            for i, name in enumerate((*r.NEW, *r.FIXED))
        }
        costs = {name: 0.07 + j * 0.1 + 0.05 * i for i, name in enumerate(r.NEW)}
        density.append(
            dict(
                picture=str(p),
                scores=vals,
                timed=costs,
                area=8 - j,
                sites=8,
                moved=j % 2 == 0,
                changed_output=j > 3,
            )
        )
    return density, matched


def test_repetition_and_synthetic_bootstrap():
    records, items = ledgers()
    k = 1529
    data = judge.summary(items, k)
    f = data["modes"]["field"]
    assert f["anls"]["delta"] == pytest.approx((0.4 - 0.42 + 0.4) / 7)
    assert f["anls"]["scaled"] == pytest.approx(((0.4 - 0.42) * 0.75 + 0.4 * 0.5) / 7)
    assert f["exact"]["rms_lower"] > 0 and f["changed_region"] == 4
    assert data["modes"]["variable"]["anls"]["rms_lower"] == 0
    assert not data["modes"]["variable"]["supports_match"]
    replay = r.assignment(items, data, k)
    assert len(replay) == 8
    s = before.summarize(records, r.NEW, k)
    intervals = r.resolution(records, s, k)
    assert len(intervals) == 22 and max(intervals + replay) < 1e-12
    bad = deepcopy(data)
    bad["modes"]["field"]["anls"]["bounds"][1] -= 0.1
    with pytest.raises(AssertionError):
        r.assignment(items, bad, k)
    s["offer"] = not s["offer"]
    with pytest.raises(AssertionError):
        r.resolution(records, s, k)
