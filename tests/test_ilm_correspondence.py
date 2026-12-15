import itertools
import pytest
from radial.ilm.correspondence import align, ends, axis, groups


def test_quarter_and_rejection():
    a = (1, 5, 9, 13)
    b = (2, 6, 10, 14)
    assert align(a, b) == ((1, 1), (2, 2), (3, 3))
    assert not align(a, b, exact=True)
    assert not align((0, 4, 8), (2, 6, 10))
    assert align((0, 4, 8), (0, 3, 8)) == ((2, 2),)
    assert align((0, 4, 8), (0, 5, 8)) == ((2, 2),)
    assert align((0, 4, 8), (0, 4, 6, 8)) == ((1, 1), (2, 3))
    boxes = [(0, 2, 1, 6), (0, 6, 2, 10)]
    assert axis(boxes, True) == (2, 6, 10)
    assert not axis(boxes, False)
    assert ends(boxes, boxes, True) == ((1, 1), (2, 2))
    assert not ends([], boxes, True)
    for x in ((1,), (-1, 1), (0, 0), (2, 1), (False, 1)):
        with pytest.raises(ValueError):
            align(x, a)


def test_all_short_lines():
    # Vary the endpoints too so retaining only the interior matches fails.
    cuts = list(itertools.chain.from_iterable(itertools.combinations(range(10), k) for k in range(2, 5)))

    def ws(c, i):
        return [abs(x - c[i]) for x in c[max(0, i - 1) : i + 2] if x != c[i]]

    for a in cuts:
        for b in cuts:
            # Independent all-pairs condition, using integer distances throughout.
            chosen = tuple(
                (i, j)
                for i, x in enumerate(a)
                for j, y in enumerate(b)
                if all(4 * abs(x - y) <= v for v in ws(a, i) + ws(b, j))
            )
            master = (len(a) - 1, len(b) - 1)
            reference = chosen[1:] if (0, 0) in chosen and master in chosen else ()
            decisions = align(a, b)
            assert decisions == reference
            assert (
                align(a, b, exact=True) == tuple((a.index(t), b.index(t)) for t in a[1:] if t in b)
                if (a[0], a[-1]) == (b[0], b[-1])
                else not align(a, b, exact=True)
            )
            for (i, u), (j, v) in groups(decisions):
                lo = max(a[i], b[j])
                hi = min(a[u], b[v])
                assert (hi - lo) * 5 >= 3 * (max(a[u], b[v]) - min(a[i], b[j]))
