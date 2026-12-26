"""Source and refusal checks, including the same miniature network at both interfaces."""

import pytest
import torch

from equisymbol.compiled_ink import Compiled
from equisymbol.visual_dialogue import surface
from research.shared_writing import measure as m, panel as p, recount as v

pytest_plugins = ["test_ilm_memory"]


def test_plan():
    protocol = (m.s.A / "protocol.md").read_text()
    assert len(set(c.name for c in p.PANEL)) == 12
    assert all(c.question in protocol for c in p.PANEL)
    assert sum(c.printed for c in p.PANEL) == 10
    assert sum(bool(c.source) for c in p.PANEL) == 6
    assert all(not c.source or c.source.is_file() for c in p.PANEL)
    assert p.PANEL[9].kind == "glyphs" and p.PANEL[8].kind == "image"


def test_ratios():
    assert v.fold([20, 19, 21, 20], [19, 19, 19, 19])["passes"]
    assert not v.fold([20, 19, 21, 20], [20, 19, 19, 19])["passes"]
    assert not v.fold([20, 19, 21, 20], [20, 20, 20, 20])["passes"]
    with pytest.raises(AssertionError):
        v.elapsed(
            dict(
                first=dict(index=0, time_s=1, uuid="x", millijoules=3000),
                last=dict(index=0, time_s=2, uuid="x", millijoules=5000),
                wall_s=0.9,
                whole_board_j=3,
            )
        )


@torch.inference_mode()
def test_schedule(desk, page, monkeypatch):
    e = Compiled(desk)
    head = e.app._gate.base.net.lm_head
    forward = head.forward
    i = 0

    def stop(x):
        nonlocal i
        i += 1
        y = forward(x)
        y[0, surface.STOPS[1] if i % 2 == 0 else 83] = 80
        return y

    monkeypatch.setattr(head, "forward", stop)
    monkeypatch.setattr(m, "endclock", m.perf_counter)
    # The real complete PNG and anonymous EQG use a real detector in the main panel.
    monkeypatch.setattr(p.exchange, "read", lambda *a: page)
    rows = []
    for c in (p.PANEL[0], p.PANEL[4], p.PANEL[5], p.PANEL[10]):
        pending = {}
        for a in p.ARM:
            if c.name == "train":
                _, old = m.replay(e, c, a)
                assert all(old)
                later, _ = m.replay(e, p.PANEL[5], a, old)
                assert later["answer"]["reused"] == old[0].state.history.n
            if c.name == "later":
                continue
            row, _ = m.replay(e, c, a)
            rows.append(row)
            for b in p.ORDER[0]:
                x = m.run_one(e, b, c, a, pending)
                assert x["hash"] == m.c.digest(m.stable(row["answer"]))
            if c.name == "en-0":
                edited, _ = m.replay(e, c, a, force="B")
                assert row["analysis"]["logits"] != edited["analysis"]["logits"]
    assert len(rows) == 9


def test_negative_zero():
    x = m.Audit()
    y = m.Audit()
    scores = torch.zeros(1, surface.SIZE)
    x.inspect(0, scores.clone())
    scores[0, 35] = -0.0
    y.inspect(0, scores.clone())
    x.marks = y.marks = [("x", 1, 1)]
    with pytest.raises(AssertionError, match="score"):
        x.match(y)
