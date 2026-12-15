from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from radial.ilm.refinement import Refinement, check, Drafts
from radial.stream_visible_reply import DRAW, LIFT, HALT, AREA
from radial.stream_visible_steps import Event, Emission


def example():
    head = Refinement(torch.eye(1, 384), torch.zeros(1), torch.eye(6, 384), torch.eye(6, 256))
    draw = Event(DRAW, -0.12, bytes(AREA), None, None, None, 0, None, 0)
    lift = Event(LIFT, -0.17, None, 0, 1, -0.8, 3, None, 1)
    stop = Event(HALT, -0.02, None, None, None, None, 0, None, 0)
    plan = Emission((draw, lift, draw, stop), "eos")
    query = torch.ones(2, 4, 384)
    query[:, 2, 0] = 0
    page = torch.ones(2, 3, 256)
    page[:, 0] = 100
    legal = torch.tensor([[False, True, True], [False, False, False]])
    return head, plan, query, page, legal


def test_preserved_context_absence_and_both_ties():
    head, plan, q, source, ok = example()
    x, z = head.emit([plan, plan], q, source, ok)
    first = x.events[0]
    assert first.verb == LIFT and first.begin == first.end == 1 and first.ties == 2
    assert first.address == pytest.approx(-0.69314718)
    assert x.events[2].verb == DRAW and x.events[2].ink == plan.events[2].ink
    assert check(plan, x) == (0,) and check(plan, z) == () and z == plan
    assert x.events[1] == plan.events[1] and x.events[3] == plan.events[3]
    with pytest.raises(ValueError):
        check(plan, replace(x, events=x.events[:1] + (replace(x.events[1], begin=1),) + x.events[2:]))


def test_no_source_on_blank():
    head, plan, q, p, ok = example()
    blank = replace(plan, events=plan.events[2:])
    q[:] = 10
    assert head.emit([blank, blank], q, p, ok)[1] == blank
    with pytest.raises(ValueError):
        head.emit([blank], q, p, ok)


def test_compression_roundtrip_and_margin(tmp_path):
    head, _, q, p, _ = example()
    short, diagnosis = head.compress(4)
    assert short.count == 2945
    assert diagnosis["spectral_error"] == pytest.approx(1.0)
    assert diagnosis["retained_square"] == pytest.approx(2 / 3)
    a, b = short.logits(q, p)
    c, d = head.logits(q, p)
    torch.testing.assert_close(a, c)
    bound = (
        q.norm(dim=2)[:, :, None] * p.norm(dim=2)[:, None, :] * diagnosis["spectral_error"] / (128**0.5)
    )
    assert (torch.abs(b - d) <= bound + 1e-6).all()
    data = short.export()
    file = tmp_path / "policy"
    file.write_bytes(data)
    loaded = Refinement.load(file, sha256(data).hexdigest())
    assert loaded.export() == data
    with pytest.raises(ValueError):
        Refinement.load(file, "xxxx")
    with pytest.raises(ValueError):
        head.compress(True)
    with pytest.raises(ValueError):
        replace(short, gate=short.gate * float("nan"))


def test_late_features_cannot_change_plan():
    head, plan, q, p, m = example()
    drafts = Drafts([plan, plan], q, p, m)
    base = head.emit(drafts.original, q, p, m)
    q[:, 1:] = 23
    changed = head.emit(drafts.original, q, p, m)
    assert base[0].events[0] == changed[0].events[0]
    assert changed[0].events[2].verb == LIFT and base[0].events[2].verb == DRAW
    assert drafts.original == [plan, plan]
