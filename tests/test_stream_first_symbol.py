import numpy as np
import pytest
from radial.stream_first_symbol import Spelling


def enumerate_strings(fields, words, prob):
    out = []
    for t in fields:
        for i in range(len(t)):
            row = []
            for space in (b"", b" "):
                for k in range(1, 9):
                    data = t[i:].encode()
                    if len(data) < k:
                        row.extend([0, 0])
                        continue
                    key = space + data[:k]
                    row.extend(
                        [
                            sum(w for j, w in zip(words, prob) if j == key),
                            sum(w for j, w in zip(words, prob) if j.startswith(key)),
                        ]
                    )
            out.append(row)
    return out


def test_prefix_mass_and_complete_symbol_aliases():
    # Includes an unknown glyph split between two symbols, whitespace, a
    # duplicate across fields, and the prefix of a nine-byte token.
    name = "𠮷".encode()
    words = [
        b"a",
        b"ab",
        b" a",
        b" abc",
        b"a\0",
        b"a\0b",
        b"abc\0",
        b"abcdefghX",
        name[:2],
        name[2:],
        name,
        name + name,
        b" " + name,
        b" ",
        b"\0a",
        b"b",
        b"babc",
    ]
    pairs = [("abc", "a\0b"), ("a\0", "babc"), ("𠮷", "𠮷𠮷𠮷"), (" ", "abcdefgh")]
    rng = np.random.default_rng(83)
    for _ in range(3):
        rng.shuffle(words)
        probs = rng.random((len(pairs), len(words) + 5))
        probs /= probs.sum(1)[:, None]
        truth = np.vstack([enumerate_strings(q, words, p) for q, p in zip(pairs, probs)])
        actual = Spelling.compile(words).masses(pairs, probs)
        assert actual.shape == (sum(len(x + y) for x, y in pairs), 32)
        np.testing.assert_allclose(actual, truth, rtol=1e-6, atol=1e-14)
        assert np.all(actual[:, ::2] <= actual[:, 1::2])


def test_short_suffix_must_stop_at_its_own_field():
    table = Spelling.compile([b"a\0", b"ab"])
    x = table.masses([("a", "b")], [[0.25, 0.25, 0.50]])
    assert x[0, 1] == 0.5 and not x[0, 2:].any() and not x[1].any()
    assert not table.masses([("ab", "a\0")], [[0.0, 0.0, 1.0]]).any()
    with pytest.raises(ValueError):
        table.masses([("a", "b")], [[0.0, 0.5]])
    with pytest.raises(ValueError):
        Spelling.compile([b"a", b"a"])


def test_non_utf8_piece_and_single_sequence():
    table = Spelling.compile([b"\xe6", b"\xe6\x97", b"\xe6\x97\xa5"])
    x = table.masses([("日", "A")], [[0.125, 0.25, 0.625]])
    assert list(x[0, :8]) == [0.125, 1, 0.25, 0.875, 0.625, 0.625, 0.0, 0.0]
