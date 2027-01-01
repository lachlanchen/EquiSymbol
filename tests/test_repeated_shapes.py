from itertools import product

import numpy as np
import pytest

from equisymbol import repeated_shapes as r

A = r.gl.EXT
C = r.CAP


def test_modes_equal_full_latent_objective():
    for n in (1, 2, 3):
        for gaps in product(
            ((0, 0, 0), (0, 1, C), (C + 2, 0, C - 1), (1, C + 2, 0), (0, C + 1, C + 1)),
            repeat=n,
        ):
            prob = np.asarray(gaps, np.int32)
            v = [r.vote(i, b"a", A + int(g.argmin()), g) for i, g in enumerate(prob)]
            full = {}
            for k in range(4):
                cost = [
                    sum(row[x] + C * (x != k) for x, row in zip(h, prob, strict=True))
                    for h in product(range(3), repeat=n)
                ]
                full[k + A] = min(cost)
            best = {k for k, t in full.items() if t == min(full.values())}
            assert r.optima(v) == best
            chosen, stats = r.decide(np.asarray([x.at for x in v]), r.groups(v))
            assert stats["tied"] == int(len(best) > 1)
            if len(best) == 1:
                winner = min(best)
                assert (
                    sum(
                        row[k - A] + C * (k != winner)
                        for k, row in zip(chosen, prob, strict=True)
                    )
                    == full[winner]
                )
            else:
                assert list(chosen) == [x.at for x in v]


def test_carry_original_page_and_weak_query():
    page = [r.vote(0, b"a", A, None), r.vote(1, b"a", A, None)]
    weak = r.vote(0, b"a", A + 1, np.array([C - 1, 0]))
    locked = r.vote(1, b"a", A + 1, np.array([C, 0]))
    p = r.groups(page)
    original = np.array([A + 1, A + 1])
    proposals, stats = r.decide(original, r.groups([weak, locked]), p)
    assert list(proposals) == [A, A + 1]
    assert list(original) == [A + 1, A + 1] and p == {b"a": page}
    assert stats["edits"] == 1 and stats["changed_groups"] == 1
    assert weak.value(A + 2) == A + 1


def test_no_conservative_rewrite_on_tie():
    a = r.vote(0, b"p", A, np.asarray([0, 1]))
    b = r.vote(1, b"p", A + 1, np.asarray([1, 0]))
    c = r.vote(2, b"q", A, None)
    names = [A, A + 1, A]
    for vs in ([a, b, c], [b, a, c]):
        output, counts = r.decide(names, r.groups(vs))
        assert output == names and counts["tied"] == 1
    moved = r.groups([a, b, c], shift=True)
    assert moved[b"p"] == [a, c] and moved[b"q"] == [b]
    with pytest.raises(ArithmeticError):
        r.decide(names, r.groups([a, b, c]), reference=lambda _: set())
    with pytest.raises(ArithmeticError):
        r.vote(0, b"a", A + 1, np.asarray([0, C]))


def test_absent_keys_do_not_transfer():
    assert r.groups([], shift=True) == {}
    with pytest.raises(ValueError):
        r.optima([])
    with pytest.raises(ValueError):
        r.Vote(0, b"", A, {A: C})
    with pytest.raises(ValueError):
        r.Vote(0, b"q", A, {A: C, A + 1: 0})
    assert r.decide([], r.groups([]))[0] == []


def test_only_visible_two_coordinate_glyphs_can_vote():
    from types import SimpleNamespace
    from PIL import Image

    p = Image.new("RGB", (24, 8), "white")
    for i in range(8):
        for j in (0, 8):
            p.putpixel((i + j, i), (0, 0, 0))
    g = r.gl
    codes = np.array([A, A + 1, A, A + 2, 0])
    f = SimpleNamespace(
        codes=codes,
        cuts=[(0, 0, 8, 8), (8, 0, 16, 8), (16, 0, 24, 8), (0, 0, 1, 1), (8, 0, 9, 1)],
        faces={},
        read=lambda *a, **kw: codes,
    )
    s = SimpleNamespace(hole=A + 2, step=1, prepare=lambda im: f)
    obj = r.Sheet(s, p, audit=True)
    assert [v.index for v in obj.votes] == [0, 1]
    assert len(r.groups(obj.votes)) == 1 and all(
        d.shape == (g.N,) for d in obj.complete.values()
    )
