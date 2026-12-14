from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from research.stream_oracle_data import shape, within, members, Screen
from research.prepare_stream_oracle import collisions, exclusions


def test_boundaries_and_random_screen():
    def pack(items):
        return np.packbits(np.isin(np.arange(1024), list(items))).tobytes()

    base = pack(range(100))
    yes = pack(range(7, 107))
    no = pack(range(8, 108))
    assert within(base, yes) and not within(base, no)
    sparse = pack(range(93))
    dense = pack(range(107))
    assert within(sparse, dense)
    extra = pack(range(108))
    assert not within(sparse, extra)
    rng = np.random.default_rng(43)
    bank = [rng.bytes(128) for _ in range(180)]
    q = [rng.bytes(128) for _ in range(60)]
    for b in bank:
        bits = np.unpackbits(np.frombuffer(b, np.uint8))
        bits[rng.choice(len(bits), int(rng.integers(0, 128)), replace=False)] ^= 1
        q.append(np.packbits(bits).tobytes())
    test = Screen()
    assert (test(q, bank) >= 0).tolist() == [any(within(x, b) for b in bank) for x in q]
    assert test([base, yes, no, bytes(128)], [base]).tolist() == [0, 0, -1, -1]
    assert test([sparse], [dense])[0] == test([dense], [sparse])[0] == 0
    assert test([extra], [sparse])[0] == test([sparse], [extra])[0] == -1
    with pytest.raises(ValueError):
        test([b"bad"], [base])
    assert exclusions(test, [yes, no, base], {"prior": [base]}) == [
        {"prior": "near"},
        {},
        {"prior": "identical"},
    ]


def test_transparent_paper_polarity_and_blank():
    a = np.full((56, 45), 255, np.uint8)
    a[12:42, 15:19] = 0
    a[17:20, 10:30] = 0

    def paint(a):
        return shape(cv2.imencode(".png", a)[1].tobytes())

    one, key, dark, _ = paint(a)
    b, k, black, _ = paint(255 - a)
    assert np.array_equal(one, b) and k == key and not dark and black
    rgba = np.zeros((*a.shape, 4), np.uint8)
    rgba[:, :, 3] = 255 - a
    assert paint(rgba)[1] == key
    assert paint(np.full_like(a, 255))[1] == bytes(128)
    with pytest.raises(ValueError):
        shape(b"not an image")


def test_conflict_group_excludes_earlier_member():
    assert collisions([b"1", b"2", b"3", b"1", b"3", bytes(128)], [1, 1, 2, 3, 2, 0]) == [
        "conflict",
        "first",
        "first",
        "conflict",
        "repeat",
        "empty",
    ]


def test_archive_addresses():
    name = "HUST-OBC/deciphered/0001/甲1.png"
    first = SimpleNamespace(
        filename=name.encode("gbk").decode("cp437"), flag_bits=0, is_dir=lambda: False
    )
    second = SimpleNamespace(filename=name, flag_bits=2048, is_dir=lambda: False)
    assert members(SimpleNamespace(infolist=lambda: [first]))[name] is first
    with pytest.raises(ValueError):
        members(SimpleNamespace(infolist=lambda: [first, second]))
