"""No held page, answer or trained parameter is needed for these checks."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from equisymbol import conditional_reader as r, context_weights as w
from research.conditional_reading import emit as e, fit, pack, project, grade


def test_packing_reconstruction_and_empty_block():
    a = torch.arange(195).view(3, 65).float()
    b = a.clone()
    b[1, :] = b[1, :] + torch.linspace(-1, 3, 65)
    code, step = w.pack(a, b)
    assert len(step) == 4 and step[0] == step[-1] == 0
    restored = w.restore(a, code, step)
    assert torch.all(
        (restored - b).abs().flatten() <= step.repeat_interleave(64)[:195] / 2 + 1e-5
    )
    # The first group stays exact. The unused upper nibble is canonical zero.
    assert torch.equal(a.flatten()[:64], restored.flatten()[:64])
    q = code.clone()
    q[0, 0] = 255
    with pytest.raises(ValueError):
        w.restore(a, q, step)
    q = code.clone()
    q[-1, -1] = 0
    with pytest.raises(ValueError):
        w.restore(a, q, step)
    out = pack.encode({"a": a}, {"a": b, "q": torch.ones(3, 64)})
    doc = pack.certify({"a": a}, {"a": b, "q": torch.ones(3, 64)}, out)
    assert doc["packed"] == 195 and doc["added"] == 192


def test_round_even_and_codec():
    a = torch.zeros(4, 16)
    b = a.clone().flatten()
    b[:7] = torch.tensor([-7.0, -0.5, -1.5, 0.5, 1.5, 6.5, 7.0])
    code, step = w.pack(a, b.view_as(a))
    assert w.restore(a, code, step).flatten()[:7].tolist() == [
        -7.0,
        0.0,
        -2.0,
        0.0,
        2.0,
        6.0,
        7.0,
    ]
    with pytest.raises(ValueError):
        w.pack(a.double(), b.double().view_as(a))
    with pytest.raises(ValueError):
        w.decode({"x": a}, {"packed.x": code, "unit.x": step, "extra": b}, {"x": a})


def test_code_alignment_and_passes():
    alpha = {ord("a"): 0, ord("b"): 4000, ord("c"): 1000, ord("中"): 11190}
    idx, v, info = project.dataset(alpha, [(1, "a中", "c"), (0, "a中", "b")])
    assert info["in_both"] == 1 and idx[0, 0] == idx[1, 0] and idx[0, 5] == idx[1, 5]
    assert v.tolist() == [0, 11190, 1000, 4000]
    matrix = np.repeat(idx, 6000, axis=0)
    matrix[::13, 5] = 1
    matrix[1::13, 5] = 0
    first = np.concatenate(fit.schedule(matrix, 127))
    assert set(first) == set(np.flatnonzero(~matrix[:, 5].astype(bool)))
    assert np.array_equal(np.concatenate(fit.schedule(matrix, 127)), first)
    assert fit.rate(4, 100) == 0.001 and fit.rate(99, 100) == 0.00005


def test_padding_invariance_and_history():
    torch.manual_seed(688)
    model = w.Condition().eval().requires_grad_(False)
    obs = np.asarray([1, 4, 2, 8, 7, 0, 10], dtype=np.uint16)
    v = r.score(model, obs, 2)
    p, q = r.classes(obs, 2)
    assert p[0, 0] == 2 and q[0, -1] == 4
    p = torch.nn.functional.pad(p, (0, 72), value=w.PAD)
    q = torch.nn.functional.pad(q, (0, 12), value=w.PAD)
    assert abs(model(p, q).item() - v) < 1.0e-5
    c = w.Choice().next(12)
    assert c.motion and not c.next(-12).motion and c.next(-1).seen == 2
    with pytest.raises(ArithmeticError):
        c.next(float("inf"))
    with pytest.raises(ValueError):
        r.classes(obs, len(obs))


def test_switch_before_attention_and_failed_ask(monkeypatch):
    import threading

    engine = NS(
        lock=threading.RLock(),
        joint=NS(role="joint"),
        motion=NS(role="motion", gap=NS(cells=(" ",)), words=[None] * 8),
        selector=None,
        limits=[0.0, 0.0],
    )

    class Fake:
        def __init__(self, tokens):
            self.cells = tokens

        def __len__(self):
            return len(self.cells)

    page = NS(
        observe=lambda q: NS(keys=np.array([0] * (len(q) + 3), np.uint16), windows=())
    )
    stream = r.Sequence(engine, page)
    monkeypatch.setattr(r, "origin", lambda e, x: Fake(tuple(x)))
    monkeypatch.setattr(r.t, "Folio", Fake)
    calls = []
    monkeypatch.setattr(r, "score", lambda *a: calls.append("score") or -10.0)
    monkeypatch.setattr(r, "_attend", lambda reader, v: calls.append(reader.role) or ())
    monkeypatch.setattr(
        r.t.ws.m,
        "combine",
        lambda *a: NS(log_odds=-3.0, language=0, left=1, right=2, probability=0.5),
    )
    monkeypatch.setattr(r.t, "quoted", lambda *a: "x")
    monkeypatch.setattr(
        r.t,
        "decision",
        lambda *a: NS(
            word=2,
            probability=0.5,
            bank_mass=0.5,
            location=np.array([1.0, 0.0, 0.0]),
            change=np.zeros(3),
        ),
    )
    read = stream.ask("ab")
    assert read.decline and read.route == "joint"
    new = stream.ask("cd", displaced=25.0)
    assert new.route == "motion" and not new.memory and new.step.combined == 5
    assert stream.ask("ef").memory
    assert stream.ask("gh").route == "joint" and stream.prior is None
    assert calls == [
        "score",
        "joint",
        "score",
        "motion",
        "score",
        "motion",
        "score",
        "joint",
    ]
    with pytest.raises(ValueError):
        stream.ask("x", forced="invalid")
    assert stream.last is None and stream.choice.seen == 0


def test_displacement_preserves_length_and_language():
    cases = [("en", 1), ("coqa", 0), ("zh", 2), ("zh", 3)]
    cycle = e.cycle(cases)
    assert cycle["en", 1] == ("coqa", 0) and cycle["zh", 2] == ("zh", 3)
    assert [e.position([2, -3], k) for k in range(4)] == [2, -3, -3, -3]
    assert e.position([], 1) == 0


def test_paired_draws_are_constant_on_cloned_differences():
    methods = {
        "full",
        "packed",
        "joint",
        "motion",
        "shared",
        "tagged",
        "words",
        "packed_displaced",
        "full_displaced",
    }
    test = {
        k: [
            dict(f1=0.1 if k == "packed" else 0.5, group=i // 2, turn=i % 3, i=i)
            for i in range(20)
        ]
        for k in methods
    }
    scores, rep = grade.estimates("coqa", test)
    assert scores["packed-full"]["loss"] == 20 and np.allclose(rep["packed-full"], -0.4)
    assert np.array_equal(rep["full-motion"], np.zeros(10000))


def test_local_tuple_reaches_all_four_attention_inputs():
    def read(window, visual, rows, details, q):
        return window, visual, rows, details, q

    reader = NS(system=NS(attention=NS(read=read)))
    view = NS(fields=lambda: iter([("left", (1, 2, 3, 4)), ("right", (5, 6, 7, 8))]))
    assert r._attend(reader, view) == (("left", 1, 2, 3, 4), ("right", 5, 6, 7, 8))
