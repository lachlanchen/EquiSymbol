from types import SimpleNamespace
from threading import RLock
import numpy as np
import pytest
import torch
from safetensors.numpy import save

from equisymbol.visual_dialogue import choice as a
from research.answer_choice import choose as d, fit, grade


def test_character_keeps_subject_while_intent_changes():
    for kind, n in (("instruction", 32), ("transfer", 24)):
        rows = list(d.triplets(kind))
        assert len(rows) == 3 * n
        for i in range(0, len(rows), 3):
            triple = rows[i : i + 3]
            assert len({r["key"] for r in triple}) == 3
            assert len({r["family"] for r in triple}) == 1
            assert [r["action"] for r in triple] == list(a.ACTIONS)


def test_remove_ambiguous_and_cross_sheet():
    rows = [
        d.row("dialogue", "a", text, role)
        for text, role in [
            ("alpha", "write"),
            ("a LPha", "write"),
            ("beta", "compose"),
            ("Ｂeta", "quote"),
            ("held", "quote"),
        ]
    ]
    selected, counts = d.screen(rows, {rows[-1]["key"]})
    assert len(selected) == 1 and selected[0]["uses"] == 2
    assert counts["excluded"] == {"conflict": 1, "held": 1}


@pytest.mark.parametrize("extra", [True, False])
def test_geometry_and_ridge(extra):
    x = np.random.default_rng(4).normal(size=(120, 23))
    y = np.arange(len(x)) % 3
    own = np.arange(len(x)) >= 90
    mod, full, check = fit.learn(x, y, own, extra)
    assert check["error"] < 1.0e-12 and check["disagree"] == 0
    assert np.allclose(check["weight"], 30.0)
    assert np.allclose(mod @ a.BASIS.T, full - full.mean(axis=1, keepdims=True))
    assert np.allclose(a.BASIS @ a.BASIS.T, np.eye(3) - 1 / 3)
    assert np.allclose(a.contrasts(x, mod), a.contrasts(x * 2, mod))
    assert np.isclose(fit.weights(y, own, extra)[own].sum(), 22.5 if extra else 0)
    with pytest.raises(ValueError):
        a.normalized(np.zeros((3, 8)))


def test_different_lengths_do_not_select_padding(monkeypatch):
    m = SimpleNamespace(lock=RLock(), trunk=SimpleNamespace(device="cpu"))
    h = torch.arange(10, dtype=torch.float32).reshape(2, 5, 1).expand(-1, -1, a.WIDTH)
    monkeypatch.setattr(a.prompt, "batch", lambda *args, **kwargs: ({}, [2, 5], None))
    monkeypatch.setattr(a.network, "encode", lambda trunk, params: h)
    assert np.array_equal(a.extract(m, [None, None])[:, 0], [1.0, 9.0])


def test_issued_checksum_and_schema(tmp_path):
    p = tmp_path / "head.safetensors"
    raw = save({"choice": np.zeros((a.WIDTH + 1, 2))})
    p.write_bytes(raw)
    assert a.Choice.load(d.c.digest(raw), p).head.shape == (2049, 2)
    with pytest.raises(ValueError):
        a.Choice.load("0" * 64, p)
    with pytest.raises(ValueError):
        a.Choice(np.zeros((2048, 2)), "")


def test_grade_missing_and_paired_groups():
    records = [
        dict(
            y=i,
            family=j,
            pred=dict(choice=(3 if j == 0 else i), geometry=0),
            uses=j + 1,
        )
        for i in range(3)
        for j in range(24)
    ]
    t = grade.table(records, "choice")
    assert t["matrix"] == [[23, 0, 0, 1], [0, 23, 0, 1], [0, 0, 23, 1]]
    assert grade.table(records, "choice", True)["n"] == 900
    assert grade.all_three(records, "choice") == 23
    gap = grade.interval(records, "geometry")
    assert gap["groups"] == 24 and gap["ci95"][0] > 0.40
    assert np.isclose(gap["delta"], 23 / 24 - 1 / 3)
