from types import SimpleNamespace
import pytest
from test_visual_trace import tiny
from equisymbol.visual_dialogue import columns, prompt, volume
from research.printed_questions.prepare import processor
from research.visual_library import fit, learn


def test_split_causal():
    trunk = tiny()
    proc = processor()
    codes = columns.digits(proc.tokenizer)
    delta, _ = learn.initialize(trunk, blocks=1, rank=4)
    plane = prompt.Plane.prepare(proc, volume.strip("a"), prompt.ASK)
    turns = [dict(count=3, y=[codes[1], codes[2], codes[0]])]
    store = SimpleNamespace(
        turns=turns, prompt=lambda row: columns.query(proc, plane, plane)
    )
    r = fit.equivalent(trunk, store, delta, [0], blocks=1)
    assert r["split"] == 0.0 and r["causal"] == 0.0 and r["changes"] == 2


def test_ledger():
    cases = [dict(count=0, y=[11, 12, prompt.END]), dict(count=5, y=[17, 15])]
    groups = [[[0] * 8, [1] * 8] for i in range(learn.STEPS)]

    def proof(n):
        return dict(labels=n, correct=n - 1, ce=1.0, token_nats=1.0)

    rows = [
        dict(step=i, lr=learn.rate(i), title=proof(24), page=proof(16))
        for i in range(1, 1 + len(groups))
    ]
    fit.audit(rows, groups, cases)
    with pytest.raises(ValueError):
        fit.audit(rows[:-1], groups, cases)
    rows[-1]["page"]["labels"] = 15
    with pytest.raises(AssertionError):
        fit.audit(rows, groups, cases)
