import numpy as np
from research.ink_in_context import press
from research.ink_in_context.compose import point, verify_swap, ink


def test_absent_or_empty():
    assert press.tight(np.zeros((3, 8))) is None
    assert press.stroke(np.zeros((2, 4), np.uint8), 6) is None
    m = np.zeros((8, 6), np.uint8)
    m[2, 3] = 177
    assert press.signature(m) == press.signature(np.array([[177]], np.uint8))
    assert press.signature(m) != press.signature(np.array([[176]], np.uint8))
    assert point(m, (2, 1, 4, 6))["rect"] == (3, 2, 4, 3)


def test_slots():
    x = dict(key="a" * 64, page="books on 25 and flowers have 81 insects")
    a = press.sites(x, [[[9, 11]], [[29, 31]]], 4)
    assert len(a) == 4 and a[:2] == [(9, 11), (29, 31)]
    for i, p in enumerate(a):
        for b in a[:i]:
            assert not press.overlap(p, b)
    assert (
        press.sites(dict(key="b" * 64, page="no words"), [[[0, 2]], [[3, 8]]], 4)
        is None
    )
    x = dict(key="d" * 64, page="一二三 乙丙 45 the other marks")
    a = press.sites(x, [[[0, 1]], [[4, 5]]], 4)
    assert len(a) == 4


def test_only_two_images_exchange():
    x = dict(lang="zh", key="a" * 64, page="读书写字，花园里。")
    a = press.sites(x, [[[0, 2]], [[5, 6]]], 2)
    one = np.zeros((5, 24), np.uint8)
    one[:, ::2] = 65
    two = np.zeros((24, 9), np.uint8)
    two[1:-1, 1:-1] = 8
    view = {}
    others = []
    for mode, q in [("first", [one, two]), ("second", [two, one])]:
        im, b = press.compose(x, a, q, False)
        raw = ink(press.png(im))
        view[mode] = [point(raw, r) for r in b]
        for j, r in enumerate(b):
            z = press.chip(raw, r)
            assert np.array_equal(z, q[j])
            z.fill(0)
        others.append(raw)
    verify_swap(view)
    assert np.array_equal(*others)
