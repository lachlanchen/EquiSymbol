import pytest

from radial.form_link import Link, POSITION, SYMBOL
from research.verify_form_link import walk, flip


def marks():
    return tuple(bytes([i + 1]) * 1024 for i in range(6))


def test_root():
    assert len(set(POSITION)) == 320
    assert len(set(SYMBOL)) == 7
    assert {x.bit_count() for x in POSITION[1:]} == {160}
    assert {x.bit_count() for x in SYMBOL} == {4}
    a = Link(marks())
    for j, v in enumerate(walk()):
        p = a.encode(j % 320, v)
        assert len(p) == 46
        assert a.decode(flip(p, (1 << 319) | 1 | (1 << 367)), 320) == (
            j % 320,
            v,
            (1, 1, 0, 0, 0, 0, 0, 1),
        )


def test_validation():
    h = marks()
    with pytest.raises(ValueError):
        Link(h[:5] + (h[3],))
    a = Link(h)
    for i, v in ((320, []), (True, []), (2, [False]), (0, [6]), (0, [2, 2])):
        with pytest.raises(ValueError):
            a.encode(i, v)
    for msg, n in [
        (b"", 1),
        (a.encode(0, []), False),
        (a.encode(9, []), 9),
        (bytes(46), 320),
        (flip(a.encode(4, []), 3 << 319), 10),
    ]:
        with pytest.raises(ValueError):
            a.decode(msg, n)
