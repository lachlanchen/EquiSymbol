"""Evaluation code uses only procedural fixtures here. Held rows stay closed."""

from hashlib import sha256
import torch
import numpy as np
import pytest
from research import emit_ilm_impressions as emit
from research import grade_ilm_impressions as grade
from research import recount_ilm_impressions as recount
from research import verify_ilm_impressions as check
from radial.ilm import mark_encoder as m
from radial.ilm.language import Input
from radial.ilm.impressions import picture


def test_ranking():
    query = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], "f")
    refs = np.array([[1, 0], [0, 1], [1, 0], [-1, 0]], "f")
    y = np.array([2, 1, 2, 3])
    first, pin = emit.summarize(query, refs)
    ranks, same = grade.rank(query, refs, y)
    assert list(ranks) == [2, 1, 4, 3]
    assert list(first[:, 4]) == [2, 1, 1, 3]
    assert list(first[:, 0]) == [0, 1, 3, 0]
    assert pin == same == sha256((query.astype("d") @ refs.T).tobytes()).hexdigest()
    pairs, error, ties = recount.measurements(first, query, refs, y, ranks)
    assert pairs == 16 and error == 0 and ties == 2
    with pytest.raises(ValueError):
        grade.rank(query, refs, [-1, 1, 0, 2])
    first[0, 0] = 2
    with pytest.raises(ArithmeticError):
        recount.measurements(first, query, refs, y, ranks)


def test_numerics():
    g = np.random.default_rng(22)
    for length in (128, 1024):
        a = emit.centered(g.integers(0, 256, (844, length), dtype=np.uint8))
        b = emit.centered(g.integers(0, 256, (275, length), dtype=np.uint8))
        emit.verify(a, len(a), length)
        targets = g.integers(len(a), size=len(b))
        first, pin = emit.summarize(b, a)
        result, second = grade.rank(b, a, targets)
        assert pin == second
        recount.measurements(first, b, a, targets, result)
    with pytest.raises(ValueError):
        emit.centered(np.ones((2, 32, 32), "B"))


def test_bootstrap():
    g = np.random.default_rng(99)
    n = 38
    values = {
        k: g.random(n) < p
        for k, p in zip(
            recount.METHODS, (0.1, 0.7, 0.9, 0.2, 0.55, 0.8, 0.45, 0.8, 0.86, 0.5), strict=True
        )
    }
    observed = grade.contrasts(values)
    assert len(observed) == 9
    assert recount.check_intervals(values, observed) < 1e-10
    assert observed["predict-detached"]["seed_counts"] == [
        int(values[f"{s}-predict"].sum()) - int(values[f"{s}-detached"].sum()) for s in recount.SEEDS
    ]


def test_far_better_mismatched_is_not_an_auxiliary_gain():
    n = 1300
    panels = {}
    for k in ("kai", "jason"):
        hits = {
            name: np.arange(n) < (50 if name == "raw" else 850 if name.endswith("detached") else 1170)
            for name in recount.METHODS
        }
        panels[k] = dict(
            n=n,
            contrasts=grade.contrasts(hits),
            methods={j: grade.counts(np.where(h, 1, 2)) for j, h in hits.items()},
        )
    choice = grade.decision(panels)
    assert not choice["auxiliary"] and choice["opt_in"] and "detached" in choice["candidate"]
    assert all(choice[k] == v for k, v in recount.choices(panels).items())
    for row in panels.values():
        row["contrasts"]["predict-moved"]["paired95_pp"][0] = 0.01
    choice = grade.decision(panels)
    assert choice["auxiliary"] and "predict" in choice["candidate"]
    panels["kai"]["contrasts"]["predict-detached"]["seed_counts"][2] = 0
    assert not grade.decision(panels)["auxiliary"]


def test_unnamed_tape():
    inp = Input()
    cells = [
        picture(row.tobytes())
        for row in np.random.default_rng(1).integers(256, size=(32, 1024), dtype=np.uint8)
    ]
    source = inp.stream(*cells)
    query = inp.stream(*cells[::3])
    torch.manual_seed(2)
    encoder = m.Encoder().eval()
    gallery = m.Gallery(encoder, source)
    _, z = m.project(encoder, query)
    top, _ = emit.summarize(z.numpy(), gallery.codes.numpy())
    result, choices, out = check.replay(encoder, gallery, source, query, top, np.arange(0, 32, 3), 4)
    assert result["one_equal"] == len(query) == result["batch_correct"]
    assert choices["batch"] == list(range(0, 32, 3))
    assert (out - z).abs().max() < 1e-5
