"""Synthetic glyph ballots and independent checks. No model or corpus needed."""

from itertools import product
import numpy as np
import torch

from equisymbol.calculation_paths import choice as v, runtime
from research.calculation_paths import emit, check, grade


def test_certificate_exhaustive():
    for n in range(1, 6):
        pool = (None, 0, 1, 2)
        for k in range(1, n + 1):
            for values in product(pool, repeat=k):
                i, final = v.prefix(values, n)
                actual = {
                    check.resolve(values + extra)
                    for extra in product(pool, repeat=n - k)
                }
                assert final == (actual == {i})


def test_later_recovers_but_earlier_tie_wins():
    assert v.prefix([1, 2, 2], 4) == (1, False)
    assert v.prefix([2, 1, 2], 4) == (0, True)
    assert v.prefix([1, 2, 2, 1], 4) == (0, True)
    assert v.prefix([None, 1, 1], 5) == (1, True)
    assert v.prefix([None] * 3, 3) == (0, True)
    assert v.prefix([None] * 3, 4) == (0, False)


def out(s, stop="eos"):
    return dict(text=s, stop=stop, output=s)


def test_vote_is_not_an_arithmetic_grader():
    rows = [
        out(s)
        for s in [
            "2+3=5 | 5",
            "0+0=03 | 3.00",
            "3 | +3",
            "4*2=8|8",
            "5 | +5",
            "1|2|3",
            "4*2=8|8",
            "2-1=1|-1",
            "3+0=3 | 3",
        ]
    ]
    assert v.choose(rows) == check.certificate(list(map(v.label, rows)))
    assert rows[v.choose(rows)["index"]]["text"] == "0+0=03 | 3.00"
    rows[-1]["stop"] = "limit"
    assert v.choose(rows)["index"] == 0
    assert v.label(out("1 | 1,004.00")) == 1004
    assert v.label(out("1 | -1,00.0")) is None


def test_inference_probes():
    n = 2 * v.SLOTS
    x = torch.randn(n, 400, generator=torch.Generator().manual_seed(44))
    x[:, 100] = 22.0
    x[0, :2] = 20
    lengths = torch.ones(400, dtype=torch.int16)
    lengths[0] = 0
    lengths[100] = 5
    room = np.resize(np.array([2, 6, 0]), n)
    r = np.concatenate([runtime.uniforms(6), runtime.uniforms(9)])
    assert np.array_equal(r[:9], runtime.uniforms(6)) and not np.array_equal(
        r[:9], r[9:]
    )
    rows = runtime.select(x, room, lengths, r[:, 0], 5)
    assert rows[0, 0] == 0 and rows[9, 0] == rows[9, 1]
    assert all(a[0] == 100 for a in rows[1::3])
    assert all(a[0] == 0 for a in rows[2::3])
    assert all(a[0] != 100 for a in rows[0::3])
    assert np.isfinite(rows).all()


def test_fork_identity():
    pos = torch.tensor([4, 5])
    valid = torch.arange(5)[None, :] < pos[:, None]
    k = torch.randn(2, 2, 5, 3)
    v1 = torch.randn_like(k)
    cache = runtime.fork((pos, valid, [(k, v1)]), 9)
    assert len(cache[2]) == 1
    for after, before in zip(
        [cache[0], cache[1], *cache[2][0]], [pos, valid, k, v1], strict=True
    ):
        assert torch.equal(after[::9], before)
        assert torch.equal(after[8::9], before)
    cache[2][0][0][0].zero_()
    assert torch.equal(cache[2][0][0][1], k[0])


def test_recount_grouped():
    items = []
    for i in range(10):
        row = dict(key=str(i), group=i // 2, corpus="main", fit_overlap=False)
        label = dict(key=str(i), answer="4")
        paths = [out("2+2=5 | 5")] + [out("2+2=4 | 4")] * 5 + [out("1+1=2 | 2")] * 3
        if i < 3:
            paths = paths[1:] + paths[:1]
        if i == 5:
            paths = []
        em = dict(
            key=str(i),
            ordinary=paths[0] if paths else None,
            status="read" if paths else "blank",
            paths=paths,
            choice=v.choose(paths) if paths else None,
        )
        (z,) = list(grade.grade([row], [label], [em]))
        check.fixed(row, label, em, z)
        items.append(z)
    d = grade.estimate(items)
    assert d["arms"]["vote"]["exact"] == 9 and d["groups"] == 5
    assert check.compare(items, d) < 1e-14


def test_same_page_lengths_bounded():
    from types import SimpleNamespace

    n = [10, 20, 300, 1404, None] + [180] * 40
    plan = list(emit.groups([SimpleNamespace(line=range(x)) if x else None for x in n]))
    assert sorted(sum(plan, [])) == [k for k, x in enumerate(n) if x]
    assert max(max(n[k] for k in batch) * len(batch) for batch in plan) <= 1408
