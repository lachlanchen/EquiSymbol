"""Tests on constructed records only, without touching any real answers."""

from copy import deepcopy
from itertools import combinations
import pytest
from research.reading_rotation import grade


def mini(order):
    vals = {
        k: 0.01 * i for i, k in enumerate(("original", "ink", "gain", "tile", "plane"))
    }
    p = {}

    def add(key, x):
        p[key] = {"lower": x - 0.001, "upper": x + 0.001}

    for a, b in combinations(order, 2):
        for v in ["photograph", "typed"]:
            add(f"{b}-{a}/{v}", vals[b] - vals[a])
    for a in order:
        add(a + "/photograph-typed", 0.0)
    row = {"metrics": {k: vals[k] for k in order}, "paired": p}
    reading = deepcopy(row)
    for a in order:
        reading["paired"][a + "/photograph-replacement"] = {"lower": 0.1, "upper": 0.3}
    return {
        "transfer": row,
        "retention": {
            "book": row,
            "reading": reading,
            "wmt22/en-zh": row,
            "wmt22/zh-en": row,
        },
    }


def tables():
    return [mini(order) for order in grade.ORDERS], mini(("original", "ink", "gain"))


def test_full_and_strict_boundaries():
    current, past = tables()
    result = grade.combine(current, past)
    axes = {k: {"ratio": 148} for k in ("plane", "tile")}
    check = grade.decisions(result, axes)
    assert check["plane_over_tile"] and not check["tile_over_plane"]
    assert all(v["improves"] and v["substitute"] for v in check["readers"].values())
    reading = result["retention"]["reading"]["paired"]
    reading["plane-tile/photograph"]["lower"] = 0
    reading["plane-ink/photograph"]["lower"] = -0.06
    result["transfer"]["paired"]["tile-original/typed"]["lower"] = -0.01
    check = grade.decisions(result, axes)
    assert not check["plane_over_tile"] and not check["tile_over_plane"]
    assert all(not v["substitute"] for v in check["readers"].values())


def test_changed_duplicate_cannot_pass():
    now, past = tables()
    now[-1]["transfer"]["metrics"]["original"] += 1
    with pytest.raises(ValueError):
        grade.combine(now, past)
