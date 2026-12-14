import pytest
import numpy as np

from research import stream_visual_dialogue as d
from radial.stream_dialogue import Turn, encode_turn
from radial import stream_codec as c


@pytest.fixture(scope="module")
def archive():
    return d.Archive()


def test_lookup_and_history(archive):
    episode = [
        Turn("user", "Xé𡚾\n "),
        Turn("history", "ø"),
        Turn("user", "水"),
        Turn("lookup", "成", "音"),
        Turn("source", "Hé 倉"),
        Turn("assistant", "水 倉"),
    ]
    tokens = [c.START]
    sizes = []
    for turn in episode:
        tokens += encode_turn(archive.codec, turn, flags=True)
        sizes.append(len(tokens))
    count = np.zeros((2, d.PAD + 1), np.uint64)
    data = np.array(tokens, np.uint16)
    address = np.array([[0, len(data), 42]], np.uint32)
    items, total = archive.index(data, address, count, capacity=3)
    assert list(items["kind"]) == [1, 2]
    assert total["turns"] == 3 and total["supervised"] == 2
    assert total["loss"] == total["retained"] and total["lookups"] == 1
    assert count[0, ord("水")] == 2 and count[1, ord("倉")] == 1
    assert sum(count[1, d.END :]) == 4
    x, y = archive.gather(data, items, 64, 26)
    for i, u in enumerate((sizes[3], sizes[5])):
        a, b = archive.independent(data[:u])
        assert x[i].tolist() == a + [d.PAD] * (64 - len(a))
        assert y[i].tolist() == b + [d.PAD] * (26 - len(b))
    assert y[0, 0] == d.END + 12 and y[0, 2] == d.END + 8
    assert y[1, :4].tolist() == [ord("水"), 32, ord("倉"), d.END]
    with pytest.raises(ValueError):
        archive.gather(data, items, 16, 26)
    for key in ("s", "t", "n", "where"):
        broken = items.copy()
        broken[key][0] += 1
        with pytest.raises(ValueError):
            archive.gather(data, broken, 64, 26)
    with pytest.raises(ValueError):
        archive.index(data, address, count, capacity=1)


@pytest.mark.parametrize(
    "string", [b"\xf0\x80", b"\xed\xa0\x80", b"\xc0\x80", b"\xff", b"\x80", b"\xf4\x90\x80\x80"]
)
def test_invalid_input(archive, string):
    octets = [c.START, c.USER] + [archive.codec.vocabulary.index(bytes([x])) | 32768 for x in string]
    data = np.array(octets + [c.END, c.ASSISTANT, 128 | 16384, c.END | 16384], dtype="<u2")
    with pytest.raises(ValueError, match="-3"):
        archive.index(
            data, np.array([[0, len(data), 1]], np.uint32), np.zeros((2, d.PAD + 1), np.uint64)
        )


def test_storage_and_flags(archive):
    data = np.array(
        [c.START, c.USER, 9 | 32768, c.END, c.ASSISTANT, 0 | 16384, c.END | 16384], dtype="<u2"
    )
    address = np.array([[0, 7, 1]], np.uint32)
    count = np.zeros((2, d.PAD + 1), np.uint64)
    items, _ = archive.index(data, address, count)
    for source in (data[:-1], data.view("<i2"), data[::-1]):
        with pytest.raises(ValueError):
            archive.index(source, address, count)
    for at in (0, 1, 2, 3, 4, 5, 6):
        u = data.copy()
        u[at] ^= 16384
        with pytest.raises(ValueError):
            archive.index(u, address, count)
    bad = np.array([[2**32 - 2, 4, 0]], np.uint32)
    with pytest.raises(ValueError):
        archive.index(data, bad, count)
    with pytest.raises(ValueError):
        archive.gather(data, items.view("V16"), 6, 2)
