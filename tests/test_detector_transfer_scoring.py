"""Issued glyph claims, omitted proposals, and independent paired inference."""

from copy import deepcopy
import pytest

from research.detector_transfer import result as r, recount as u


def one():
    gold = [
        ("present", "11", [[0, 0, 10, 10]]),
        ("present", "1.1", [[0, 0, 10, 10]]),
        ("absent", "?", []),
        ("present", "11", [[0, 0, 10, 10]]),
        ("unreadable", None, []),
    ]
    data = dict(
        values=[dict(status=k, target=v, ids=[0] if b else []) for k, v, b in gold],
        candidates=[dict(box=[0, 0, 10, 10])],
    )
    raw = dict(
        seconds=0.1,
        decode_s=0.05,
        boxes=[[0, 0, 5, 10]] * 24,
        paths=[[2, 2, 0, 2]] * 24,
    )
    sites = [1, 1, 0, 0, 0]
    raw["fields"] = [
        dict(status="ok", value="11" if j else "?", site=j, witness=bool(j))
        for j in sites
    ]
    raw["scores"] = [[int(k == j) for k in range(25)] for j in sites]
    score = r.base.scores(data, "independent", raw)
    score["proposals"] = r.proposals(raw, data, score)
    return gold, raw, score


def test_location_includes_boundary():
    gold, raw, score = one()
    assert score["proposals"] == dict(
        declined_with_location=1,
        well_placed_punctuation=1,
        recoverable=2,
        recoverable_misses=1,
    )
    u.raw.verify(gold, list(u.raw.compact(raw)), raw["boxes"], score["fields"])
    u.check_locations(raw, gold, score)
    raw["paths"][0] = [2, 2]
    with pytest.raises(AssertionError):
        u.check_locations(raw, gold, score)


def test_bootstrap_and_repeated_images():
    gold, _, score = one()
    rows = []
    for i in range(6):
        arms = {k: deepcopy(score) for k in r.METHODS}
        arms["outside"]["fields"][i % 5]["exact"] = False
        arms["outside"]["seconds"] = 0.15 + 0.003 * i
        rows.append(
            dict(
                rgb=str(i // 2),
                statuses=[t[0] for t in gold],
                arms=arms,
                duplicate=True,
            )
        )
    prior = r.base.report(rows)
    output = r.summary(rows, prior)
    check = u.examine(rows, output)
    assert check["images"] == 3 and check["fields"] == 270
    assert not u.decide({"x": output})["transfer"]
    assert u.decide({"x": output}) == r.criterion({"x": output})
    output["comparisons"]["outside_vs_inside"]["grounded"]["hi"] = 0.1
    with pytest.raises(AssertionError):
        u.examine(rows, output)


def test_tied_bounds_are_ineligible():
    comp = {
        "outside_vs_" + k: {
            f: {"lo": 200.0}
            for f in (
                "exact",
                "present_exact",
                "grounded",
                "time_ratio",
                "resident_ratio",
            )
        }
        for k in ("inside", "independent", "form", "questions")
    }
    groups = {k: dict(comparisons=deepcopy(comp)) for k in ("validation", "test")}
    assert all(r.criterion(groups)["hundredfold"].values())
    z = groups["test"]["comparisons"]
    z["outside_vs_questions"]["time_ratio"]["lo"] = 100.0
    assert not r.criterion(groups)["hundredfold"]["time_ratio"]
    assert r.criterion(groups)["hundredfold"]["resident_ratio"]
    z["outside_vs_independent"]["present_exact"]["lo"] = -0.02
    assert r.criterion(groups) == u.decide(groups)
    assert not any(r.criterion(groups)["hundredfold"].values())
