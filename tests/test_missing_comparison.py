"""No label, camera or scoring bypass at the evaluation boundary."""

from copy import deepcopy
import pytest
import torch
from equisymbol import layout_camera as certificate
from research.missing_evidence import stats, emit, grade
from research.reading_transfer import emit as original
from research.visual_reading import emit as base, requests


def rows(a, b, c, d, e):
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
                arm: system(pair) for arm, pair in zip(stats.SYSTEMS, (a, b, c, d, e), strict=True)
            },
        )
        for k in stats.r.NAMES
        for i in range(4)
    ]


def test_retained_projection():
    tensors = {"early.weight": torch.randn(128, 18), "encoder.bias": torch.randn(16)}
    proof = certificate.retained(tensors)
    assert proof == certificate.retained({**tensors, "early.weight": tensors["early.weight"].neg()})
    assert proof != certificate.retained({**tensors, "encoder.bias": tensors["encoder.bias"] + 1})
    for invalid in [torch.zeros(127, 18), torch.full((128, 18), float("nan"))]:
        with pytest.raises(ValueError):
            certificate.retained({**tensors, "early.weight": invalid})


def test_registration_choice():
    miss, single, both = (0, 0), (1, 0), (1, 1)
    fixture = rows(miss, single, single, single, both)
    output = stats.decide(stats.bootstrap(fixture, 58), "ordinary")
    assert output["latent"] and output["reading"] == "missing"
    fixture = rows(miss, single, both, both, both)
    output = stats.decide(stats.bootstrap(fixture, 58), "interaction")
    assert not output["latent"] and not output["improves"] and output["reading"] == "interaction"
    assert output["preferred"] == "early"
    for item in fixture:
        s = item["systems"]["missing"]
        for v in ("clean", "jpeg"):
            s["joint-" + v + "-erased"] = s["joint-" + v]
    assert not stats.decide(stats.bootstrap(fixture, 58), "ordinary")["comparisons"]["missing/ordinary"][
        "passes"
    ]


def test_control_merge():
    data = rows(*[(1, 0)] * 5)
    for i, o in enumerate(data):
        o.update(id=i, overlap=False)
    now, earlier = deepcopy(data), deepcopy(data)
    for x in now:
        for arm in stats.PREVIOUS:
            del x["systems"][arm]
    for x in earlier:
        for arm in stats.ARMS:
            del x["systems"][arm]
    damaged = deepcopy(earlier)
    damaged[-1]["systems"][stats.BASE]["glyph"][0]["exact"] = False
    with pytest.raises(ValueError):
        grade.merge_prior(deepcopy(now), damaged)
    with pytest.raises(ValueError):
        grade.merge_prior(deepcopy(now), earlier[::-1])
    assert grade.merge_prior(now, earlier) == data


def test_old_schedule_compatibility():
    pages = [dict(key=k, id=i, questions=("A", "B")) for k in stats.r.NAMES for i in range(128)]
    metadata = [dict(clean="png", jpeg="jpeg") for d in pages]
    plan = original.study("ordinary")
    calls = list(base.work(plan, pages, metadata, "joint"))
    assert len(calls) == 6144 and len(list(requests.sweeps(calls))) == 768
    assert len([x for x in calls if x["format"] == "glyph"]) == 2048
    for k in stats.ARMS:
        assert calls == list(base.work(emit.study(k), pages, metadata, "joint"))
