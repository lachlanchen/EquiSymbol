"""Integrity and batching checks at the image boundary."""

from collections import Counter
import zlib

import pytest

from equisymbol.paired_stream import PairedStrip, pack, parts
from radial.stream_exchange import HEADER, BLOCK
from radial.stream_folio import Folio, Glyph
from research.glyph_studio import individual as audit


def packet():
    from PIL import Image

    data = Image.new("RGBA", (16, 24), "white")
    data.putpixel((4, 7), (0, 0, 0, 255))
    s = Folio((Glyph.from_image(data),))
    raw = PairedStrip(s, s).eqr
    lo, hi = parts(raw)
    head = HEADER.unpack_from(lo)
    assert head[-1] == 1
    offset = HEADER.size + head[-2]
    w, h, n = BLOCK.unpack_from(lo, offset)
    alternate = zlib.compress(zlib.decompress(lo[-n:]), 0)
    record = lo[:offset] + BLOCK.pack(w, h, len(alternate)) + alternate
    assert record != lo
    return raw, pack(record, hi), pack(lo, record)


def test_camera_packaging():
    a, b, c = packet()
    log = Counter()
    assert audit.reopen(a, audit.digest(a), log) == audit.reopen(
        b, audit.digest(b), log, source=True
    )
    assert log == Counter(packets=2, original_recompressed=1)
    for data, pin, source in [(a, b, True), (b, b, False), (c, c, True)]:
        with pytest.raises(AssertionError):
            audit.reopen(data, audit.digest(pin), log, source=source)


def test_shape_must_match():
    stats = Counter()
    current, archived = (1, (1, 2, 4)), (2, (1, 3))
    audit.match("probe", current, archived, archived, current, stats, 1)
    assert stats["changed_path"] == 1 and stats["first_difference_at_1"] == 1
    for large, small in [(archived, archived), (current, current)]:
        with pytest.raises(ValueError):
            audit.match("probe", current, archived, large, small, stats, 1)


def test_missing_group_rejected():
    def ready(n):
        return dict(calls=n, single=n, archive=n)

    items = dict(
        spaces=dict(shape=ready(12)),
        numbers=dict(shape={"work": ready(12), "number": ready(12)}),
        figures=dict(shape=ready(16)),
    )
    assert audit.accepted(items)
    items["numbers"]["shape"]["work"]["archive"] -= 1
    assert not audit.accepted(items)
