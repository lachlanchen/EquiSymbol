"""Image-bound address choices, including ties and opaque insertions."""

from dataclasses import replace
import itertools
import math
import pytest

from equisymbol import Glyph, Folio
from equisymbol.choices import GlyphBank
from radial.ilm import choices

g = Glyph(1, 1, b"abcd")
z = Glyph(1, 1, b"abcE")
o = Glyph(1, 1, b"abcF")
symbols = [(b"A", g), (b"B", z), (b"\xff", g), (b"C", z), ("字".encode(), z)]
bank = GlyphBank(symbols)
word = Folio((z, g, z))


def test_cartesian():
    seen = set()
    for a, b, c in itertools.product((1, 3, 4), (0, 2), (1, 3, 4)):
        seq = a, b, c
        out = bank.pack(word, seq)
        seen.add(out)
        assert bank.unpack(word, out) == seq
        assert bank.resolve(word, out) == tuple(symbols[j][0] for j in seq)
        size = bank.size(word, seq)
        assert (size.ambiguous, size.selected, size.choice_bits, size.total_bytes) == (3, 3, 5, len(out))
        assert out[choices.HEADER.size] == (1, 3, 4).index(a) + (b // 2) * 3 + 6 * (1, 3, 4).index(c)
    assert len(seen) == 18


def test_unknown_same_pixels_replacements():
    q = bank.pack(word, (4, 2, 3))
    v, r = bank.splice(word, q, 0, 1, Folio((replace(z, text="古"),)))
    assert word == v and q != r and bank.unpack(v, r) == (None, 2, 3)
    v, r = bank.splice(v, r, 1, 1, Folio((o, z)))
    assert bank.unpack(v, r) == (None, None, None, 2, 3)
    v, r = bank.splice(v, r, 1, 3, Folio(()))
    assert bank.resolve(v, r) == (None, b"\xff", b"C")
    v, r = bank.splice(v, r, 0, 1, Folio((z,)), [3])
    assert bank.unpack(v, r) == (3, 2, 3)
    with pytest.raises(ValueError):
        bank.splice(v, r, 0, 1, Folio((z,)), [2])


def test_image_order_dictionary_and_checksums():
    p = bank.pack(word, (3, 2, 4))
    other = Folio((z, o, z))
    with pytest.raises(ValueError):
        bank.unpack(other, p)
    for rows in [list(reversed(symbols)), symbols[:-1] + [(b"Z", z)]]:
        with pytest.raises(ValueError):
            GlyphBank(rows).unpack(word, p)
    for j in range(len(p)):
        with pytest.raises(ValueError):
            bank.unpack(word, p[:j] + bytes([p[j] ^ 1]) + p[j + 1 :])
    with pytest.raises(ValueError):
        bank.unpack(word, p + b"x")
    with pytest.raises(ValueError):
        bank.unpack(word, p[:-1])


def test_out_of_range_and_padding():
    def enc(v):
        with pytest.raises(ValueError):
            bank.unpack(word, v + choices._check(v))

    p = bank.pack(word, (1, 2, 4))
    for i in range(18, 256):
        enc(p[: -choices.CHECK - 1] + bytes([i]))
    enc(p[: -choices.CHECK] + b"\0")
    p = bank.pack(word, (None, None, 1))
    for i in [0, 7, 8, 255]:
        enc(p[: choices.HEADER.size] + bytes([i, 0]))
    enc(p[: choices.HEADER.size])


def test_variable_length_choices():
    for n in (0, 1, 7, 8, 9, 35, 512, 4096):
        q = Folio((z,) * n)
        seq = tuple([4] * n)
        assert bank.size(q, seq).choice_bits == math.ceil(n * math.log2(3))
        for code in [seq, (None,) * n, tuple(None if i % 2 else 3 for i in range(n))]:
            v = bank.pack(q, code)
            assert bank.unpack(q, v) == code and bank.pack(q, bank.unpack(q, v)) == v
    one = GlyphBank([(b" ", z)])
    q = Folio((z,) * 100)
    assert one.size(q, [0] * 100).choice_bits == 0


def test_malformed_and_explicit():
    for s in [(), [(b"x", g), (b"x", z)], [(b"", g)], [("A", g)]]:
        with pytest.raises(ValueError):
            GlyphBank(s)
    for s in [(1,), [1, 2, 3, 4], [2, 2, 3], [3, False, 4], [1, 1.0, 1], [5, 0, 3], [-1, 2, 3]]:
        with pytest.raises(ValueError):
            bank.pack(word, s)
    with pytest.raises(ValueError):
        bank.pack(Folio((o,)), (4,))
    assert bank.matches(replace(z, suggested="王", line=4)) == (1, 3, 4)


def test_context_and_projection():
    from radial.ilm.print_choice import Recorder, emitted
    from types import SimpleNamespace

    hook = Recorder(SimpleNamespace(pick=lambda t: SimpleNamespace(row=t + 1, ties=1)))
    assert hook.pick(5).row == 6
    with hook.record() as a:
        hook.pick(2)
        with pytest.raises(RuntimeError), hook.record() as b:
            hook.pick(7)
            raise RuntimeError
        hook.pick(3)
    assert hook.active.get() is None and a == [(2, 3, 1), (3, 4, 1)] and b == [(7, 8, 1)]
    stream = [
        dict(verb=0, width=1, offset=0),
        dict(verb=1, width=2, offset=1),
        dict(verb=2, width=0, offset=3),
    ]
    assert emitted(stream, [(3, 2), (5, 4), (2, 1)]) == ((3, None, None), 1)
    with pytest.raises(ValueError):
        emitted(stream, [(0, 1)])


def test_public_recorded_reply():
    from equisymbol import Reply, Lens
    from equisymbol.choices import chosen

    out = Reply(
        word,
        Lens((None, "个", None)),
        "eos",
        tuple(dict(action=tag) for tag in ("draw", "lift", "draw")),
        trace=dict(choices=bank.pack(word, (4, None, 1))),
    )
    assert chosen(out, bank).text == "字个B"
    with pytest.raises(ValueError):
        chosen(replace(out, trace={}), bank)
    with pytest.raises(ValueError):
        chosen(replace(out, trace={"choices": bank.pack(word, [4, 0, 1])}), bank)
