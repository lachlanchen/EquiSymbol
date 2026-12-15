import numpy as np
from research.ilm_book_controls import Geometry, cut
from research.ilm_book_ocr import lines, find, Word


def test_ties():
    z, n = cut([(1.0, True), (0.7, False), (0.6, True), (0.5, False)])
    assert z == 1.0 and n == 3
    assert cut([(-1.0, True)])[1] == 0


def test_raw_silhouette():
    f = Geometry.from_fit([(32 + 1, 4 * 32 + 3, 2)])
    p = np.eye(9, 268, dtype=np.uint8)
    h, v = next(f.rank(p, np.zeros(9), p[1:3][None], [2]))
    assert h == (33, 131) and v == 1.0
    assert next(f.rank(p, np.arange(9), p[1:3][None], [2]))[1] == -1.0


def test_ocr():
    inp = b"header\n5\t1\t3\t2\t1\t1\t1\t2\t15\t6\t60\tAdded[OE]\n"
    a = lines(inp, (40, 40))
    assert find(a, "added") == ((1, 2, 16, 8),) * 2
    assert find(a, "add") == (None, None)
    items = [Word(k, (i, 0, i + 1, 10)) for i, k in enumerate(["-Alphabet", "[", "16", "]!"])]
    assert find([items], "alphabet") == ((0, 0, 1, 10), (1, 0, 4, 10))
    assert find([items[:2], items[2:]], "alphabet") == (None, None)
