"""Tests use no dictionary pages, trained weights or unpublished material."""

from collections import Counter
from random import Random
import numpy as np
import pytest

from research import emit_stream_insertion as flow
from research.prepare_stream_insertion import make, eligible, schedule


def test_permutation_rehearsal():
    rng = Random(84)
    for _ in range(500):
        for key in ("木", "letter"):
            p, q, i = make(rng, "试验甲乙丙丁不同位置" * 12, key)
            assert p[i : i + len(key)] == q[i : i + len(key)] == key
            assert len(p) == len(q) and Counter(p) == Counter(q)
            assert eligible(p, q, key, i, set()) and not eligible(p, q, key, i, {flow.prior.h(p)})


def test_ambiguity():
    assert not eligible("aaa", "aaa", "aa", 0, set())
    assert not eligible("问甲", "甲问", "甲", 1, set())


def test_identical_schedule():
    lens = np.tile(np.arange(1, 97), 500)
    a = schedule(84, lens)
    b = schedule(84, lens.copy())
    assert sorted(np.concatenate([i for n, i in a])) == list(range(len(lens)))
    for (n, i), (m, j) in zip(a, b, strict=True):
        assert n == m and np.array_equal(i, j)
        assert (lens[i] <= n).all() and (lens[i] > n - 16).all()


def fake(reply=True):
    x = dict(title="pixels", call=dict(selected=dict(field="question", begin=0, end=1)))
    if reply:
        x.update(entry="a", found="letter", reply=dict(answer="step", visual="png", page="folio"))
    return x


def case(fresh):
    r = {k: fake(fresh) for k in (flow.METHODS if fresh else flow.RANGES)}
    return dict(source=dict(folio="input"), streams=["q"], results=r)


@pytest.mark.parametrize("i", [0, 5233, 5234, 6257])
def test_bindings(tmp_path, monkeypatch, i):
    monkeypatch.setattr(flow, "OUTPUT", tmp_path)
    monkeypatch.setenv("INVOCATION_ID", "unit")
    payload = case(i >= 5234)
    dig = flow.checkpoint(i, "A", lambda: payload)
    assert flow.restore(i, "A", dig) == (payload, "unit")
    assert flow.checkpoint(i, "A", lambda: 1 / 0) == dig
    with pytest.raises(AssertionError):
        flow.restore(i, "B", dig)
    f, marker = flow.task(i)
    marker.write_bytes(marker.read_bytes() + b" ")
    with pytest.raises(ValueError):
        flow.restore(i, "A", dig)


def test_disallow_different_page(tmp_path, monkeypatch):
    monkeypatch.setattr(flow, "OUTPUT", tmp_path)
    monkeypatch.setenv("INVOCATION_ID", "unit")
    payload = case(True)
    a = payload["results"]["intact"]
    a.pop("reply")
    a.update(reuse="spell", entry="changed")
    dig = flow.checkpoint(5300, "A", lambda: payload)
    with pytest.raises(AssertionError):
        flow.restore(5300, "A", dig)
