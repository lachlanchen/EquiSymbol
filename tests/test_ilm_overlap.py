from itertools import product
import random
import pytest

from radial.ilm.overlap import Index, key
from radial.stream_folio import Glyph


def reference(x, y):
    a = [0] * len(x)
    for i in range(len(x)):
        for j in range(len(y)):
            k = 0
            while i + k < len(x) and j + k < len(y) and x[i + k] == y[j + k]:
                k += 1
            a[i] = max(a[i], k)
    return a


def test_exhaustive_both_sides():
    words = [x for n in range(7) for x in product((0, 1), repeat=n)]
    for q in words:
        tree = Index(q)
        for p in words:
            assert tree.runs(p) == (reference(q, p), reference(p, q))


def test_address_alphabet():
    rand = random.Random(268)
    for _ in range(150):
        u = rand.randrange(1, 30)
        q = [rand.randrange(u) for _ in range(40)]
        p = [rand.randrange(u) for _ in range(84)]
        assert Index(q).runs(p) == (reference(q, p), reference(p, q))
        assert Index(q).runs(p) == Index([f"{v}b" for v in q]).runs([f"{v}b" for v in p])
    a = Glyph(1, 1, bytes(4), text="a")
    assert key(a) == key(a.anonymous()) and key(a) != key(Glyph(1, 1, b"x000"))
    with pytest.raises(TypeError):
        key(b"")
