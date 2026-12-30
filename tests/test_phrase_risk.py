"""Prediction, grouping and training checks on generated tensors only."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from equisymbol import phrase_risk as eye, phrase_runs, phrase_reader as model
from research.phrase_risk import train, grade, emit, verify


def test_aggregation_geometry_and_pullback():
    x = torch.tensor(
        [[-810.0, 800.0, -700.0, 900.0], [0.25, -0.15, 0.2, -5.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    w = torch.tensor([[4, 1, 2, 0], [1, 2, 1, 0]])
    total = w.sum(1)
    for key in eye.MODES:
        y = eye.pool(x, w, key)
        (g,) = torch.autograd.grad(y.sum(), x)
        expected = w.double() / total[:, None]
        if key == "local":
            expected *= torch.exp((x - y[:, None]).masked_fill(w == 0, 0))
        assert torch.allclose(g, expected)
        assert torch.allclose(g.sum(1), torch.ones_like(y))
        for i in range(2):
            dense = torch.repeat_interleave(x[i], w[i])
            d = (
                dense.mean()
                if key == "average"
                else dense.logsumexp(0) - total[i].double().log()
            )
            assert abs(float((d - y[i]).detach())) < 1e-10
    local = eye.pool(x, w, "local")
    assert (eye.pool(x, w, "average") <= local).all()
    assert (local <= x.detach().masked_fill(w == 0, -torch.inf).max(1).values).all()
    assert torch.allclose(eye.pool(x + 1, w, "local"), local + 1)


def test_read_through_actual_single_field():
    torch.manual_seed(23)
    vocab = phrase_runs.Lexicon(
        [[], [], [], [], [1], [2], [3], [2, 3], [3, 2]],
        [0.0, 0.0, 0.0, -16.0, -2.0, -2.0, -2.0, -1.0, -1.0],
    )
    n, q = 17, 4
    keys = np.asarray([1, 2, 3, 1] + [1, 2, 3, 1] * 3 + [3], np.uint16)
    observations = torch.randn(n, 384)
    details = np.zeros((n, 18), np.float32)
    base = model.Reader(len(vocab.scores))
    net = eye.base.law.Network(base).eval().requires_grad_(False)
    models = {k: eye.Detector().eval().requires_grad_(False) for k in eye.MODES}
    raw = eye.base.Run(net, vocab, False)
    reader = eye.Run(net, vocab, models, False)
    part = NS(first=0, stop=n - q, bounds=(0, n - q), address=lambda *_: None)
    before = raw.read(part, keys, observations, details, q)
    after = reader.read(part, keys, observations, details, q)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    (signal,) = reader.take()
    assert reader.take() == [] and sum(signal["width"]) == q
    assert len(signal["width"]) < q
    assert not net.base.pick._forward_pre_hooks

    # Force bank and span outputs in turn, regardless of random logits.
    class Proxy:
        def __init__(self, net):
            self.net = net
            self.base = net.base

        def __call__(self, f, b):
            record = self.net(f, b)
            return record._replace(first=record.first + 60)

    inputs = phrase_runs.Lexicon.group(vocab, keys, np.array([[q, n - q]]))
    f = model.Field(
        torch.as_tensor(inputs.words[:, : inputs.lengths[0]]).long(),
        torch.tensor(inputs.owners[None]).long(),
        observations[None],
        torch.tensor(details[None]),
        torch.tensor([[q, n - q]]),
    )
    v, b = eye.observe(Proxy(net), f, torch.tensor([[0, n - q]]))
    score = train.outcomes(v, f.sizes, torch.tensor([-1]))[0]
    vraw = eye.base.law.summary(v).flatten().numpy()
    E = eye.base.EXTRAS
    result = eye.base.decision([part], [(vraw[:E], vraw[E:].reshape(-1, 4)[q:])])
    assert int(score[0]) == result.left and int(score[1]) == result.right - result.left
    assert abs(score[2].item() - result.probability) < 1.0e-6
    assert (
        train.outcomes(v._replace(first=v.first - 120), f.sizes, torch.tensor([-1]))[
            0, 3
        ]
        == 0
    )
    assert int(b.width.sum()) == q


def test_proposal_owner_and_abstentions():
    row = dict(
        start=0, end=5, width=[2, 1], scores={"average": [-1, 2], "local": [-2.0, 0.0]}
    )
    tape = dict(
        question={"marks": 3},
        page={"marks": 13},
        answer={"marks": 4},
        word=None,
        probability=0.7,
        start=5,
        end=9,
        signals=[row, row | {"start": 5, "end": 13}],
    )
    m = emit.measure(tape)
    assert m["owner"] == 1 and m["range"] == [2, 3] and m["risk"]["average"] == 0
    specs = {
        k: dict(mean=[0.0] * n, scale=[1.0] * n, weight=[0.1] * n, intercept=-0.1)
        for k, n in [("strength", 4), ("local", 5), ("average", 5)]
    }
    examples = [tape, tape | {"word": 0}, None]
    recs = list(
        emit.flag(
            [dict(trace=t) for t in examples],
            {k: eye.Credibility.restore(m) for k, m in specs.items()},
        )
    )
    for t, r in zip(examples, recs, strict=True):
        assert verify.verify_scores(specs, t, r) < 1e-12
    assert not recs[1]["accepted"] and not recs[2]["accepted"]
    with pytest.raises(AssertionError):
        emit.measure(tape | {"signals": [row]})


def test_small_fit_no_calibration_leak():
    torch.manual_seed(1)
    n = 130
    length = 1 + torch.arange(n) % 3
    total = int(length.sum())
    states = eye.View(
        torch.randn(total, 384),
        torch.ones(total),
        torch.randn(n, 384),
        torch.randn(n, 384),
    )
    bank = train.Bank.from_parts([states], [length])
    df = dict(
        reserved=np.arange(n) >= 129, items=np.arange(n), absent=np.arange(n) % 3 == 1
    )
    order = np.arange(n)[::-1].copy()
    fitted = []
    for mode in eye.MODES:
        blob, raw, record = train.train(bank, order, df, mode)
        assert np.isfinite(raw).all() and all(
            e["rows"] == 129 and e["steps"] == 2 for e in record["epochs"]
        )
        assert train.recover(blob, "cpu")
        fitted.append(record["initial"])
    assert fitted[0] == fitted[1]


def test_two_resamplings_match():
    rows = []
    for k in range(6):
        for corpus in ["wiki", "reddit", "squad"]:
            for j in range(2 if corpus == "squad" else 5):
                rows.append(
                    dict(
                        position=k,
                        cluster=k // 2,
                        corpus=corpus,
                        supported=(k + j) % 2 == 0,
                        accepted=["local"] if j % 2 else ["quotes", "peak", "average"],
                    )
                )
    for corpora in (("wiki", "reddit"), ("squad",)):
        x = verify.intervals(rows, corpora, 30270201)
        y = grade.statistic(rows, len(corpora) == 1)
        for key in x:
            assert np.allclose(np.array(x[key]), y[key], rtol=0, atol=1.0e-12)
