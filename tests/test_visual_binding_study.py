"""Small independent fixtures for optical class training and the frozen comparison."""

from collections import Counter
from dataclasses import asdict
from copy import deepcopy
import itertools
import json
import numpy as np
import pytest
import torch
from research.visual_binding import fit, seal, result, recount
from equisymbol.visual_dialogue import visual_binding as v


def test_pixels_to_anonymous_observations_and_targets():
    d = fit.prepare.MAX
    frames = np.zeros((2, 96, 512), "u1")
    cells = np.zeros((2, d, 3), "<f4")
    cells[:, :2] = [[[2, 4, v.HAN], [41, 4, 0]], [[2, 4, 1], [25, 4, v.HAN - 1]]]
    spans = np.array([[0, 0, 2], [0, 1, 2]])
    x, valid, y = fit.extract(v.eye.Locator().eval(), (frames, cells, spans), "cpu", 2)
    assert y.tolist() == [1, 0] and valid.sum() == 4
    assert x.shape == (2, d, 10)
    assert torch.isfinite(v.Population()(x, valid)).all()
    spans[0, 1] = 1
    with pytest.raises(AssertionError):
        fit.extract(v.eye.Locator().eval(), (frames, cells, spans), "cpu", 2)


def test_schedule_and_optimiser_parameters():
    d = fit.schedule()
    assert len(d) == 4608 and int(d.size) == 1179648
    for u in d.reshape(24, -1):
        assert np.array_equal(np.sort(u), np.arange(49152))
    assert abs(fit.rate(192) - 0.003) < 1e-17 and abs(fit.rate(4608) - 0.00006) < 1e-10


def test_exhaustive_code_from_locked_data():
    rng = np.random.default_rng(7)
    stats = Counter()
    for step in range(250):
        n = 1 + step % 13
        targets = rng.choice([0, 3, v.HAN, v.HAN - 1, v.HAN + 1], n).tolist()
        abc = rng.integers(-5, 5, size=(3, n)).tolist()
        s = v.scan(targets, *abc)
        val = float(rng.normal())
        record = dict(**s.record(val), labels=targets, roles=abc)
        arms = {}
        for m in v.MODES:
            indices = s.best(m, val).span()
            op = v.eye.Opening(
                None, "internal", indices, (), [targets[i] for i in indices]
            )
            arms[m] = dict(opening=asdict(op))
        r = json.loads(json.dumps(dict(arms=arms, audit=record)))
        seal.audit_scan(r, stats)
        original = deepcopy(r)
        r["audit"]["choices"]["equal"] = [90, 200]
        with pytest.raises(AssertionError):
            seal.audit_scan(r, Counter())
        assert result.diagnostics(original, True) is None or original["audit"]["sign"]
    assert stats["scans"] == 250 and stats["competing"] >= 100


def test_whole_entry_draws_count_each_view_once():
    rng = np.random.default_rng(12)
    rows = []
    bases = {}
    draws = np.random.default_rng(result.s.SEED)
    for g, kind in itertools.product(result.PANELS, result.GROUPS):
        batch = []
        for rank, view, j in itertools.product(range(64), result.VIEWS, (0, 1)):
            arms = {}
            for k in v.MODES:
                correct = bool(rng.integers(2))
                arms[k] = dict.fromkeys(
                    (
                        "title",
                        "right",
                        "complete",
                        "correct",
                        "ink",
                        "address",
                        "changed",
                    ),
                    correct,
                )
            batch.append(
                dict(
                    cohort=g,
                    pool=kind,
                    rank=rank,
                    language=("en", "zh")[j],
                    view=view,
                    index=j,
                    arms=arms,
                    trace=None,
                )
            )
        rows.extend(batch)
        bases[g + "/" + kind] = result.report(
            batch, draws.integers(64, size=(10000, 64))
        )
    d = recount.repeat(rows, bases)
    assert not d["primary"] and d["intervals"] == 40
    z = deepcopy(bases)
    z["original/sign"]["contrasts"]["legal"]["single"]["gains"] += 1
    with pytest.raises(AssertionError):
        recount.repeat(rows, z)
