from pathlib import Path
import numpy as np
import pytest
from radial.stream_codec import StreamCodec, START, END
from research.stream_page_index import Index, EDGE, PAD


def codec():
    return StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")


def test_pieces_utf8_and_excluded_records():
    c = codec()
    raw = "the first answer\n句讀◆\U0010ffff" + chr(0)
    encoded = [START, *c.encode(raw), END]
    # Split every character into bytes for the last record.
    split = [START, *[c.vocabulary.index(bytes([j])) for j in raw.encode()], END]
    n = len(encoded)
    records = np.array(encoded * 3 + split, dtype="<u2")
    reader = Index(c, [records, np.array(split, dtype="<u2")], width=5)
    addresses, freq = reader.enumerate(0, [(n, n)])
    m = np.array([EDGE, *map(ord, raw), EDGE], np.int32)
    assert freq.sum() == len(m) * 3
    assert freq[EDGE] == 6 and freq[ord("讀")] == 3
    flat = reader.get(np.stack((addresses * 0, addresses), 1)).ravel()
    assert np.array_equal(flat[flat != PAD], np.tile(m, 3))
    assert (flat == PAD).sum() == -len(m) % 5 + (-2 * len(m)) % 5
    a, _ = reader.enumerate(1)
    assert np.array_equal(reader.get(np.stack((a * 0 + 1, a), 1)).ravel()[: len(m)], m)
    with pytest.raises(ValueError):
        reader.get(np.array([[1, (1 << 40) + 999999]], np.uint64))
    with pytest.raises(ValueError):
        reader.enumerate(0, [(0, n + 1)])
    with pytest.raises(ValueError):
        reader.enumerate(0, [(n, n), (n, n)])
    with pytest.raises(ValueError):
        reader.get(np.array([[2, a[0]]], np.uint64))


def test_strict_decoding():
    c = codec()
    bad = (b"\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xf0\x9f")
    data = [
        np.array([START, *[c.vocabulary.index(bytes([k])) for k in w], END], dtype="<u2") for w in bad
    ]
    data.extend(
        np.array(i, dtype="<u2") for i in ([END], [START, START, END], [START, 65535, END], [START])
    )
    dec = Index(c, data, 4)
    for j in range(len(data)):
        with pytest.raises(ValueError):
            dec.enumerate(j)


def test_window_within_bpe():
    c = codec()
    pieces = next((i, v) for i, v in enumerate(c.vocabulary) if len(v) > 7 and v.isascii())
    stream = np.array([START, pieces[0], END], dtype="<u2")
    reader = Index(c, [stream], width=1)
    addresses, freq = reader.enumerate(0)
    np.testing.assert_array_equal(
        reader.get(np.stack((addresses * 0, addresses), 1)).ravel(), [EDGE, *pieces[1], EDGE]
    )
    assert freq.sum() == len(pieces[1]) + 2
