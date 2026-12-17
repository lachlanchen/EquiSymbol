"""No label, camera or scoring bypass at the evaluation boundary."""

from copy import deepcopy
import pytest
from research.grouped_reading import stats, emit, grade
from research.reading_transfer import emit as original
from research.visual_reading import emit as base, requests


def rows(a, b, c, d, e, f, g):
    def response(status, j):
        return dict(
            slot=j,
            exact=bool(status),
            strict=bool(status),
            spelling=bool(status),
            both_criteria=bool(status),
            failed=None,
            reachable=True,
            holes=0,
            sites=[int(status)],
            unique=True,
            eos=True,
            empty=False,
            unsupported=False,
            on_page=True,
        )

    def score(flags):
        return [response(v, j) for j, v in enumerate(flags)]

    def system(flags):
        out = {}
        for key in ("glyph", "joint-clean", "joint-jpeg"):
            out[key] = score(flags)
            out[key + "-erased"] = score((0, 0))
        for k in ("qwen-question", "qwen-clean", "qwen-jpeg"):
            out[k] = score((0, 0) if k == "qwen-question" else (1, 0))
        return out

    return [
        dict(
            key=k,
            systems={
                arm: system(pair) for arm, pair in zip(stats.SYSTEMS, (a, b, c, d, e, f, g), strict=True)
            },
        )
        for k in stats.r.NAMES
        for i in range(4)
    ]


def price(sec):
    return {
        "joint-" + v: dict(calls=384, unchanged=384, full=dict(median_seconds=sec))
        for v in ("clean", "jpeg")
    }


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("short", [False, True])
def test_decision(latent, short):
    miss, half, both = (0, 0), (1, 0), (1, 1)
    all_rows = rows(miss, half, half, half, half, miss, both)
    prev = dict(reading="original", preferred="missing" if latent else "early", latent=latent)
    for j, row in enumerate(all_rows):
        row.update(id=j, overlap=False)
        if short:
            row["systems"].pop("deletion")
    before, fresh = deepcopy(all_rows), deepcopy(all_rows)
    arms = ["grouped"] if short else stats.ARMS
    for old, new in zip(before, fresh, strict=True):
        for arm in arms:
            del old["systems"][arm]
        for arm in stats.CONTROLS:
            if arm != stats.BASE:
                del new["systems"][arm]
    with pytest.raises(ValueError):
        grade.merge_prior(deepcopy(fresh), before[::-1], arms)
    assert grade.merge_prior(fresh, before, arms) == all_rows
    results = stats.bootstrap(fresh, 55)
    ok = {prev["preferred"]: price(1), "grouped": price(0.6)}
    out = stats.decide(results, prev, ok)
    assert out["eligible"] and out["reading"] == "grouped"
    assert ("grouped/deletion" not in out["comparisons"]) == short
    ok["grouped"] = price(1.2)
    assert stats.decide(results, prev, ok)["reading"] == "original"
    for item in fresh:
        x = item["systems"]["grouped"]
        x["joint-clean-erased"] = x["joint-clean"]
    ok["grouped"] = price(0.5)
    assert not stats.decide(stats.bootstrap(fresh, 50), prev, ok)["eligible"]


def test_old_schedule_compatibility():
    pages = [dict(key=k, id=i, questions=("A", "B")) for k in stats.r.NAMES for i in range(128)]
    metadata = [dict(clean="png", jpeg="jpeg") for d in pages]
    plan = original.study("ordinary")
    calls = list(base.work(plan, pages, metadata, "joint"))
    assert len(calls) == 6144 and len(list(requests.sweeps(calls))) == 768
    assert len([x for x in calls if x["format"] == "glyph"]) == 2048
    for k in stats.ARMS:
        assert calls == list(base.work(emit.study(k), pages, metadata, "joint"))
