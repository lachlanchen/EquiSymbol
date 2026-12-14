import numpy as np
import pytest
from research import stream_reply_illustrations as f


@pytest.fixture(scope="module")
def edition():
    table = (b"a", b"b", b"\xcf", b"\x8b", b"x") + (b"?",) * (f.TEXT - 5)
    alias = np.array([1000001, 1000002], np.uint32)
    frequent = np.ones(f.d.END, np.uint8)
    frequent[alias] = 0
    direct = np.array([0, 1, f.FIRST, 2, 3, f.FIRST + 1, f.FIRST, f.FIRST + 1, f.FIRST, 0], np.uint32)
    obj = np.array([1, 0], np.uint32)
    return f.Reader(table, alias, direct, obj, frequent)


def test_genuine_steps(edition):
    rows = np.array([[0, 7, 3, 0, 2]], np.uint32)
    x, y = edition.reference(rows[0])
    stats, details = edition.pack(rows)
    assert sum(details[0, edition.targets]) == 3 and sum(details[1, edition.targets]) == 2
    assert x[5] == ord("ϋ") and y[:2] == [1000001, 1000002]
    q, a = edition.pack(rows, 16, 8)
    assert q[0, : len(x)].tolist() == x
    assert a[0, :3].tolist() == [[1, 0, 6, 7], [0, ord("a"), 0, 0], [2, 0, 0, 0]]
    assert stats[0, 0] == 3


@pytest.mark.parametrize("row", [[0, 5, 1, 0, 1], [0, 4, 3, 0, 1], [0, 72, 3, 0, 2], [5, 1, 1, 0, 2]])
def test_no_external_pictures(edition, row):
    with pytest.raises(ValueError):
        edition.pack(np.array([row], np.uint32))
