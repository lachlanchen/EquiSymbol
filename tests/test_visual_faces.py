from hashlib import sha256
import gzip
import pytest

from radial.visual_faces import Faces
from radial.form_ink import as_glyph, Directory
from radial.stream_folio import Glyph, Folio


def px(k):
    return bytes([k]) * 1024


def mapping():
    # Repeated entries, duplicate primary images, conflict with a primary and
    # two different targets for one nonprimary are all distinct cases.
    one = [px(i) for i in [0, 1, 2, 3, 3, 1, 2, 1, 2]]
    two = [px(i) for i in [0, 2, 8, 9, 9, 7, 7, 8]] + [None]
    data, stat = Faces.compile(one, two)
    return Faces.read(reversed(one), data, stat["sha256"]), data, stat


def test_identity_and_ambiguity():
    f, _, r = mapping()
    assert (r["missing"], r["ambiguous"], r["protected"], r["changes"]) == (1, 2, 1, 1)
    for k in range(256):
        x = px(k)
        assert f(x) == (px(3) if k == 9 else x)
        assert f(f(x)) == f(x)
    assert f(px(0)) == px(0)


def test_whole_channel_including_alpha():
    f, _, _ = mapping()
    g = as_glyph(px(9))
    d = Directory([(11, px(3))])
    altered = g.rgba[:7] + b"\xfe" + g.rgba[8:]
    cells = [
        Glyph(32, 32, g.rgba, text="X"),
        Glyph(32, 32, altered),
        Glyph(32, 32, g.rgba[:1] + b"\x01" + g.rgba[2:]),
        Glyph(64, 64, g.rgba * 4),
        as_glyph(px(9)[:-1] + b"\x08"),
    ]
    source = Folio(tuple(cells))
    assert [f.find(d, k) for k in source.cells] == [11, None, None, None, None]
    assert f.observe(source)[0] == px(3) and source.cells[0].rgba == g.rgba


def test_stale_bank_or_damage():
    _, data, _ = mapping()
    pin = sha256(data).hexdigest()
    with pytest.raises(ValueError):
        Faces.read([px(1)], data, pin)
    with pytest.raises(ValueError):
        Faces.read([px(i) for i in range(4)], data + b"0", pin)
    broken = gzip.compress(gzip.decompress(data)[:-1])
    with pytest.raises(ValueError):
        Faces.read([px(i) for i in range(4)], broken, sha256(broken).hexdigest())
    with pytest.raises(ValueError):
        Faces.compile([px(1)], [px(0)])
    with pytest.raises(ValueError):
        Faces.compile([px(1)], [b"x"])


def test_enumerated_surfaces():
    from itertools import product

    one = list(map(px, range(1, 4)))
    for sequence in product(range(1, 6), repeat=3):
        two = list(map(px, sequence))
        data, s = Faces.compile(one, two)
        m = Faces.read(one, data, s["sha256"])
        for k in range(7):
            v = px(k)
            possible = {a for a, b in zip(one, two) if b == v}
            assert m(v) == (next(iter(possible)) if len(possible) == 1 and v not in one else v)
            assert m(m(v)) == m(v)


def test_paired_address_keeps_source_under_relabel_and_bit_errors(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from radial.form_ink import TITLES, print_cell
    from radial.form_reader import Board, Answer
    from radial.form_link import Link
    from radial.trace_print import PrintReader
    from radial.stream_ink_sheet import unpack

    first = print_cell("水", 0)
    second = print_cell("水", 1)
    keys = tuple(print_cell(c) for c in TITLES)
    b, s = Faces.compile([first], [second])
    relation = Faces.read([first], b, s["sha256"])
    board = Board(keys, ((None,) * 6,), Directory([(0, first)]))
    volume = SimpleNamespace(
        channel=Link(keys),
        board=board,
        pins={},
        art=lambda _: None,
        identify=lambda _: None,
        refs=[],
        rows=[dict(head="水", fields=[None] * 6, pron="", meaning="")],
    )
    r = PrintReader(volume, relation)
    src = Folio((replace(as_glyph(second), text="立"),))
    r.choose = lambda q: [Answer(0, 0, (2, 3), True, None)]
    d = r.deliver(src)
    assert d.reply.cells[0] == as_glyph(second) != as_glyph(first)
    assert len(d.reply) == 3 and d.detail["projection_changed"]
    assert d.detail["heading"] == "水"
    attacked = int.from_bytes(d.packet, "little") ^ ((1 << 79) - 1)
    r.choose = None
    again = r.deliver(d.original, packet=attacked.to_bytes(46, "little"))
    assert again.reply == d.reply and sum(again.detail["channel"]["corrected"]) == 79
    dst = tmp_path / "ask"
    again.save(dst)
    assert unpack((dst / "ask.html").read_bytes()) == src.strip_labels()
    g = src.cells[0]
    mixed = replace(g, rgba=g.rgba[:-1] + b"\xfe")
    altered = r.deliver(Folio((mixed,)), packet=d.packet)
    assert altered.reply.cells == (mixed.anonymous(),)
    assert altered.detail["heading"] is None
