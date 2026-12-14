import numpy as np
import pytest
from hashlib import sha256
from research import collect_stream_draws as census, pack_stream_draws as painter


def test_account_only_real_drawing_slots():
    arr = np.array(
        [[[0, 3, 0, 0], [0, 3, 0, 0], [1, 4, 0, 0], [4, 0, 0, 0], [2, 0, 0, 0]], [[5, 1, 0, 0]] * 5]
    )
    counts = np.zeros(5, dtype=np.int64)
    assert census.count_batch(arr, counts) == (5, 2)
    assert counts.tolist() == [0, 0, 0, 2, 0]
    arr[0, 0, 1] = -1
    with pytest.raises(ValueError):
        census.count_batch(arr, counts)


def test_visual_aliases_and_unobserved_prints():
    images = np.array([[k] * 256 for k in [13, 2, 3, 13, 5, 7]], dtype="u1")
    labels = np.array([65, 66, 67, 94, 9729, 333])
    counts = np.array([4, 6, 6, 3, 0, 0])
    a, f, forward, inv = painter.quotient(labels, images, counts)
    assert f.tolist() == [7, 6, 6, 0, 0]
    assert forward[0] == forward[3] == 0 and inv[0] == -1
    for key, idx, px in zip(labels, forward, images, strict=True):
        assert np.array_equal(a[idx], px)
        assert inv[idx] == (-1 if idx == 0 else key)
    assert sha256(a[1]).digest() < sha256(a[2]).digest()
    b, g, _, rev = painter.quotient(labels[::-1], images[::-1], counts[::-1])
    assert np.array_equal(b, a) and np.array_equal(g, f) and np.array_equal(rev, inv)


def test_nonfinite_width_and_duplicate_key_rejected():
    a = np.arange(4)
    with pytest.raises(ValueError):
        painter.quotient(a, np.zeros((4, 128), "u1"), a)
    with pytest.raises(ValueError):
        painter.quotient(np.zeros_like(a), np.zeros((4, 256), "u1"), a)
