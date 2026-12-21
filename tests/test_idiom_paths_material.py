import numpy as np
from research.idiom_paths import material as m


def test_preserve_multiple_slots_and_edges():
    (a, p), (b, q) = m.blanks("#idiom23#ABC#idiom987#end")
    assert (a, b) == ("#idiom23#", "#idiom987#")
    assert p[:30] == [""] * 30 and p[30:37] == [None] * 4 + list("ABC")
    assert p[37:41] == q[23:27] == q[30:34] == [None] * 4
    assert q[27:30] == list("ABC") and q[34:37] == list("end") and q[-27:] == [""] * 27
    assert len(q) == len(p) == 64


def test_match_must_be_contiguous_and_known(tmp_path):
    program = m.compiler(tmp_path)
    a, b = (tmp_path / v for v in ("a", "b"))
    gen = np.random.default_rng(0)
    x = gen.integers(1, 8192, size=(7, 64), dtype=np.uint16)
    y = gen.integers(1, 8192, size=(7, 10, 4), dtype=np.uint16)
    row = x[3].copy()
    row[30:34] = y[3, 9]
    keep = np.zeros((4, 64), dtype="<u2")
    keep[0, 40:] = row[14:38]
    keep[1, :24] = x[4, 40:]
    keep[2, :23] = x[5, :23]
    keep[3, 0] = x[5, 23]
    keep.tofile(a)
    x[6, 20:55] = np.arange(35)
    x[6, 31] = 0
    x[6, 49] = 8192
    corrupt = x[6].copy()
    corrupt[:19] = 0
    corrupt[55:] = 8192
    corrupt.tofile(b)
    found, info = m.overlap(program, x, y, [a, b])
    assert info["windows"] == [4, 1] and found.shape == (2, 7, 10)
    assert found[0, 3, 9] and found[0, 4].all() and found.sum() == 11
    assert np.array_equal(
        m.matched(np.array([2, 1, 1, 3]), found[0]), [False, False, True, True]
    )
