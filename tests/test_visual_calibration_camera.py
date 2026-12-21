from types import SimpleNamespace as Obj
import torch
import numpy as np
import pytest
from equisymbol import visual_calibration as v, visual_quotation as q
from research.visual_calibration import probability as p


def cell(h):
    return Obj(width=32, height=32, rgba=bytes([h]) * 4096)


def test_shape():
    a, b, x = cell(0), cell(1), cell(2)
    engine = Obj(
        register=[a, b],
        shapes={v.key(a): 1, v.key(b): 2},
        device=torch.device("cpu"),
        sparse=True,
        attention=Obj(heads={"reader": object()}),
    )
    rule = v.Filter({v.key(a): -1.5, v.key(b): 1}, {})
    fast = q.Reader(engine, rule)
    for seed in ([a, b], [a, b, b, x], [x, b], [x, x]):
        marks = Obj(cells=seed)
        group, keys = fast.question(marks)
        assert group == rule.assign(marks)
        assert np.array_equal(keys, [engine.shapes.get(v.key(g), 0) for g in seed])
    assert len(fast.index) == 2 and not fast.compact


def test_decline():
    x = Obj(probability=0.5)
    view = Obj(answer=lambda att: x)
    att = Obj(take=lambda: dict(reader=1.0, reader_presence=1.0))
    cuts = dict(
        hit=[0.5, 0.9],
        product=[0.2, 0.4],
        common=0.2,
        mass=[0.4, 0.45],
        common_hit=0.5,
        original=0.45,
        confidence=0.5,
        presence=0.5,
    )
    a, b = [q.decide(view, att, g, cuts) for g in range(2)]
    assert a.answer is x and b.answer is None and b.verdict.proposal is x
    assert b.choices["common"] and not b.choices["primary"] and b.choices["common_hit"]
    assert b.verdict.cutoff == 0.4


def test_qualification(monkeypatch):
    monkeypatch.setattr(p.c, "PIN", lambda f, h: None)
    monkeypatch.setattr(p, "files", lambda: {"a": "v"})
    rec = dict(fit=1, profile=2, files=p.files(), qualified=True, stream=False)
    assert not p.validate(rec, 1, 2)
    with pytest.raises(ValueError):
        p.validate(rec | {"qualified": False}, 1, 2)
    with pytest.raises(ValueError):
        p.validate(rec, 1, 3)


def test_storage():
    assert p.old.scratch(150, 11113) == 150 * (132 * 32 + 2) * 4
    assert p.new.scratch(150, 11113) == 150 * (3 * 32 + 2) * 4
