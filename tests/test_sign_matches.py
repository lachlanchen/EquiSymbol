"""Search sees only the marks. Apply the centre test after preserving all ties."""

from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from equisymbol import sign_matches as signs
from research.local_glance import identity as a


def test_ink_and_empty():
    p = Image.new("L", (8, 5), 255)
    for i in (0, 2, 6):
        p.putpixel((i, 2), 0)
    m = signs.Marks.read(
        p, [(0, 2, 1, 3), (1, 0, 5, 5), (5, 3, 6, 4), (-1, -1, -1, -1)]
    )
    assert m.find(m) == ((0, 1), (0, 1), (), ())
    for mode in signs.ORDER:
        assert m.find(m, mode) == ((0, 1), (0, 1), (), ())
    assert signs.keys(Image.new("L", (16, 16), 127))[2:] == (None, None)
    assert signs.keys(Image.new("L", (16, 16), 128))[2:] == (b"\xff" * 32, b"\xff" * 8)


def test_loss_and_ambiguity():
    p = np.array([[0, 1], [1, 1]], np.uint8)
    q = np.ones_like(p)
    x = a.altered(2, 2, p.tobytes())
    y = a.altered(2, 2, q.tobytes())
    assert x[1] != y[1] and x[2] == y[2]
    assert x[3] != y[3] and x[4] != y[4]
    assert a.collisions({"a": Counter("古木木"), "b": Counter("今人")}) == dict(
        marks=5, shapes=2, ambiguous=2, affected=5, tied=1, forced=2
    )


def test_strict_centres():
    c = [(1, 2, "人"), (2, 2, "木"), (3, 2, "土"), (9, 4, "木")]
    xy = np.array([[0, 0, 2, 3], [2, 0, 4, 3], [3, 2, 4, 3]])
    assert a.assign(c, xy).tolist() == [0, -1, -1, -1]


def test_mistaken_tied_question():
    b = signs.Marks(tuple((i,) * 4 for i in (1, 1, 2)))
    q = signs.Marks(tuple((i,) * 4 for i in (1, 2, 2)))
    stats = defaultdict(Counter)
    a.evaluate(
        (b, "河木川", [0, 1, 2], "木山川"), (q, "河谷川", [0, 1, 2], "木川人"), stats
    )
    key = stats["trim"]
    assert key["exists"] == key["misread_reachable"] == 2
    assert key["clean"] == key["misread_clean"] == 1
    assert key["false_absent"] == 1 and key["false"] == 2
    assert key["any"] == 2 and stats["name"]["any"] == 1
    assert stats["name"]["clean"] == 1


def test_zero_unidentified_in_sparse_archive():
    # A completed question had no unidentified mark, so the key was absent.
    rows = {"page": {"exact": 8}, "question": {"exact": 6, "other": 1, "han": 7}}
    camera = Counter(
        pictures=452, queries=7, isolated=7, misread=1, reachable=2, exists=3
    )
    a.verify({"camera": {"trim": camera}}, rows, {"page": 8, "question": 7})
