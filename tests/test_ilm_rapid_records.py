"""Ledger, copy-vs-draw and paired resampling checks without a corpus."""

import numpy as np
import pytest
from research.glyph_law.replay import recount as audit
from radial.stream_visible_steps import Event, Emission
from equisymbol.rapid import Counts

m = audit.m


def sample():
    ink = bytes(range(256))
    q = m.pen.Page((1, m.pen.square(ink)))
    complete = Event(2, -0.1, None, None, None, None, 0, None, 0)
    draw = Event(0, -0.2, ink, None, None, None, 0, None, 0)
    lift = Event(1, -0.3, None, 1, 1, 0.0, 1, None, 1)
    a, b = (m.pen.Answer.render(q, Emission((v, complete), "eos")) for v in (draw, lift))
    return q, a, b


def test_same_pixels_different_program():
    q, a, b = sample()
    assert a.cells == b.cells
    assert m.record.read(q, m.record.write(q, b)) == b
    r = audit.compare(a, b)
    assert r["first"] == 0 and r["ink"] and not r["exact"]


def data():
    q, a, b = sample()
    for i in range(72):
        family = ("opus" if i < 32 else "flores") if i < 64 else "transfer"
        key = i // 2 if i < 64 else (i - 64) // 6
        req = m.base.old.plan.Question(str(i), 192, q, len(q.positions))
        yield m.Case(family, str(key), req, b)


def test_samples_keep_both_directions_and_rank_together():
    workload = [c.address() for c in data()]
    x = np.zeros(72)
    x[:64:2] = -0.25
    x[1:64:2] = 0.25
    x[64:70] = np.array([-1] * 3 + [1] * 3)
    x[70:] = [1, -1]
    r = audit.paired(workload, x)
    assert r["units"]["transfer"] == [6, 2]
    assert r["interval"] == [0, 0]
    assert audit.paired(workload, x + 0.5)["interval"] == [0.5, 0.5]


@pytest.mark.parametrize("mismatch", [True, False])
def test_complete_workload_and_timing_guard(tmp_path, monkeypatch, mismatch):
    rows = list(data())
    q, a, b = sample()
    root = tmp_path / "shared"
    binding = dict(translations="aa", retention="bb")
    monkeypatch.setattr(m, "PUBLIC", tmp_path)
    monkeypatch.setattr(m, "LOCAL", tmp_path)
    monkeypatch.setattr(m, "roster", lambda *args: (binding, rows))
    monkeypatch.setattr(m.base.src, "bounds", lambda *args: None)

    def packet(n, i, route):
        diff = mismatch and n == 1 and i == 71
        chosen = b if diff else a
        c = Counts(2, 8, 2, 1, 0) if diff else Counts(1, 4, 2, 0, 0)
        return m.packet(
            n,
            i,
            rows[i].question,
            (chosen, c if route == "replay" else None, 0.5 if route == "replay" else 1),
        )

    records = m.save_rows(
        root / "replies.jsonl.gz", (packet(n, i, t) for n, t in enumerate(m.ORDER) for i in range(72))
    )
    test = m.save_rows(
        root / "prefix.jsonl.gz",
        [dict(index=0, used=1, responses=[packet(-2, 0, t) for t in m.ORDER[:2]])],
    )
    prime = m.save_rows(root / "warm.jsonl.gz", [packet(-1, 0, t) for t in m.ORDER[:2]])
    report = root / "meter.json"
    m.write(
        report,
        dict(
            binding=binding,
            workload=[c.address() for c in rows],
            source_capacity=4,
            decisions=192,
            warm=prime,
            records=records,
            prefix=test,
            start={},
            end={},
            board_joules=None,
            cost=dict(allocated=1, cgroup_peak=1, wall_seconds=1, swap=0),
            passes=[
                dict(route=t, start={}, end={}, board_joules=None, seconds=36 if t == "replay" else 72)
                for t in m.ORDER
            ],
        ),
    )
    audit.recount("shared", m.sha(report))
    r = audit.read(root / "result.json")
    assert r["speed"] == 2 and r["passed"] != mismatch and not r["release_identical"]
    assert r["release"]["matches"] == 0 and r["release"]["changed"] == 0
    assert r["replay"]["different_program"] == int(mismatch)
