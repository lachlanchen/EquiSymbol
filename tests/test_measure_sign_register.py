"""Exercise the measurement on a fixed set of generated pixels."""

from hashlib import sha256

import numpy as np

from radial.stream_folio import Folio, Glyph
from equisymbol import scan_plane, sign_register as wire
from research.document_reading import witness
from research.sign_register import measure as m


def test_delivery_recount():
    m.bind()
    q = Folio(
        tuple(scan_plane.atlas()[k] for k in (5, 6, 7, 5))
        + (Glyph(1, 1, b"abcd"), Glyph(2, 1, b"abcdef12"), Glyph(1, 1, b"abcd"))
    )
    wanted = [1, 4, 5, 6]
    gold = scan_plane.project(q.cells, unknown=wanted)
    trial = m.measure(
        "fixture",
        q,
        np.random.default_rng(m.SEED),
        unknown=wanted,
        old=dict(codes=witness.codes(gold), text=scan_plane.terminal(gold)),
    )
    x = m.summary([trial])["fixture"]
    assert x["marks"] == 7 and x["corrected"] == 7 * 31
    assert (
        x["unspelled"] == 4 and x["distinct"] == x["loads"] == 3 and x["max_peak"] == 1
    )


def test_collision_remains_unreadable_as_text():
    a, b = [Folio((Glyph(2, 1, c * 8),)) for c in (b"1", b"3")]
    assert witness.codes(scan_plane.project(a.cells)) == witness.codes(
        scan_plane.project(b.cells)
    )
    frames = [wire.pack(g).payload for g in (a, b)]
    assert m.legacy(frames[0]) == m.legacy(frames[1]) == scan_plane.UNKNOWN
    assert wire.unpack(frames[0]).folio == a and wire.unpack(frames[1]).folio == b
    assert frames[0] != frames[1]
    for g in [a, b]:
        v = witness.pack(g)
        assert witness.restore(v) == g
        assert sha256(v).hexdigest() == witness.e.token(v)
