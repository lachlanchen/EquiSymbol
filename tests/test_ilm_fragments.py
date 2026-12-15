from itertools import combinations
from radial.ilm.fragments import boundaries, interior, local, matches, paired


def test_all_partitions():
    inputs = [a for n in (2, 3, 4) for a in combinations(range(10), n)]

    def norm(a):
        return [(i, left, r) for i, (left, r) in enumerate(zip(a, a[1:]))]

    def cuts(a):
        return [(i, s, min(abs(s - t) for t in a if t != s)) for i, s in enumerate(a)]

    arr = {a: (norm(a), cuts(a)) for a in inputs}
    for a in inputs:
        p, x = arr[a]
        for b in inputs:
            q, y = arr[b]
            exact = tuple(
                (i, j)
                for i, left, r in p
                for j, t, u in q
                if 5 * max(0, min(r, u) - max(left, t)) >= 3 * (max(r, u) - min(left, t))
            )
            assert tuple(matches(a, b)) == exact
            quarters = tuple((i, j) for i, s, u in x for j, t, v in y if 4 * abs(s - t) <= min(u, v))
            assert tuple(boundaries(a, b)) == quarters
            keep = []
            for rule in local, interior:
                m = n = 0
                for (i, u), (j, v) in rule(a, b):
                    assert m <= i < u and n <= j < v
                    assert 5 * (min(a[u], b[v]) - max(a[i], b[j])) >= 3 * (
                        max(a[u], b[v]) - min(a[i], b[j])
                    )
                    if rule is local and i + 1 == u and j + 1 == v:
                        keep.append((i, j))
                    m = u
                    n = v
            assert tuple(keep) == exact


def test_segments_do_not_cross_holes():
    from PIL import Image
    from hashlib import sha256
    from radial.ilm.paper import Layout

    page = Image.new("RGBA", (32, 5), "white")
    a = [(0, 0, 5, 5), (5, 0, 7, 5), (7, 0, 17, 5), (17, 0, 32, 5)]
    b = [(0, 0, 5, 5), (5, 0, 17, 5), (17, 0, 24, 5), (24, 0, 32, 5)]
    lay = Layout(page, page.size, False, 0.0, ((a, b),), sha256(page.tobytes()).hexdigest())
    one, two = tuple(paired(lay))
    assert one[2] == ((1, 1),)
    assert two[2] == ((1, 1), (2, 3))
    assert not tuple(local((), ()))


def test_retention_and_merged():
    from research.measure_ilm_fragments import locations

    ref = [(0.0, 0.0, 4.0, 4.0), (4, 0, 9, 4), (9, 0, 14, 4)]
    a = ((0, 0, 4, 5), (4, 0, 9, 5), (9, 0, 14, 5))
    b = ((0, 0, 9, 5), (9, 0, 14, 5))
    v = locations([(a, b)], ref, False)
    assert v["aligned"]["fine"] == v["local"]["fine"] == 1 / 3
    assert v["local"]["coverage"] == 1
    v = locations([(a, ((2, 0, 4, 5), *a[1:]))], ref, False)
    assert v["aligned"]["covered"] == 0
    assert v["local"]["covered"] == v["interior"]["covered"] == 2
