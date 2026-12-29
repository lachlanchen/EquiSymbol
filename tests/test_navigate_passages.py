from random import Random

import numpy as np
from research.reading_navigation import passages as h, lessons as lsn


def test_end_and_unprintable():
    assert list(h.pieces("a" * 12)) == [(0, "a" * 12)]
    assert len(list(h.pieces("a" * 224))) == 1
    assert list(h.pieces("a" * 225))[1] == (160, "a" * 65)
    assert list(h.pieces("a" * 225 + "\0" + "a" * 12)) == [(0, "a" * 224)]


def test_overlap_coverage():
    held = "q" * 31 + "v"
    guard = lsn.Shield([dict(q="hello", norm="q", windows=[held], original="small")])
    assert not guard.clear("xx" + held + "xy")
    assert not guard.clear("small")
    assert guard.clear("x" + held[:-1] + "x")
    assert not guard.offer("hi", "q")
    assert not guard.offer("hello", "his")
    assert guard.offer("he", "qq")


def test_legal_repetitions_and_missing_members():
    lines = {"aba" * 5: (0, 0, 0), "q" * 32: (1, 0, 0)}
    pick = lsn.choose("q", "abaaba", list(lines), Random(0))
    r = lsn.pack("q", "abaaba", lines, pick, 0, 4)
    table = np.array([r], dtype=lsn.TABLE)
    assert lsn.verify(table, 128) == 1
    assert int(np.unpackbits(table["starts"]).sum()) == 4
    assert len(pick) == 2 and len(lsn.choose("q", "never", list(lines), Random(0))) == 0
    tiles = np.arange(128 * 128, dtype=np.uint16).reshape(128, 128).astype(np.uint8)
    reduced = lsn.limit(table, 3, tiles)
    assert len(reduced) == 6 and table["x"].max() == 6


def test_physical_overlap_and_hard_negative():
    lines = ["ZY", "qZY", "ZxY", "q", "y", "qq", "abc", "ccc"]
    group = lsn.choose("qq", "ZY", lines, Random(12))
    assert len(group) == 4 and ("ZY", 2) in group and ("qq", 0) in group
    assert h.overlap("qq")("qq") > h.overlap("qq")("q")
