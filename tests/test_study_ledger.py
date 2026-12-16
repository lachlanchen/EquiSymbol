"""Reconstruct paper and screen outcomes from byte-level records only."""

from copy import deepcopy
from hashlib import sha256

import pytest

from radial.stream_folio import Glyph, Folio
from research.ilm_model.atlas.desk import score, collect


def f32(arm):
    # One unit score at the selected action and four zeros.
    return [0x3F800000 * int(i == arm) for i in range(5)]


def test_actual_token_path():
    for s in ("请先显示水的小篆，再显示金文。", "Ab  \n  B", "\ufeffµ\u0301☁", "𐀀水□"):
        source, ids, bpe = collect.contents(s)
        assert source == s and len(ids) == len(s.encode()) and 0 < len(bpe) <= len(ids)


def fixture():
    def test(word, n):
        return Glyph(n, n, bytes([word, word, word, 255]) * (n * n))

    glyph = test(128, 16)
    picture = test(18, 128)
    text = test(150, 32)
    data = (picture, glyph, text)
    plate = dict(position=1, stage=1, imageStage=4, raster=sha256(picture.rgba[::4]).hexdigest())
    row = dict(
        input=[2, 0, 2],
        sheet=dict(plates=[plate]),
        lifted=[dict(cell=1, event=1, **plate)],
        events=[
            dict(action="draw", cells=[1], binary32=f32(0)),
            dict(
                action="lift",
                cells=[2, 0],
                begin=2,
                end=3,
                origin=dict(section="question", first=0, stop=2),
                binary32=f32(1),
            ),
            dict(action="halt", cells=[], binary32=f32(2)),
        ],
        ledger=[1, 2, 0],
        size=3,
        stop="eos",
    )
    return row, data, {glyph.rgba[::4]}


def test_ledger():
    r, p, d = fixture()
    lift, count, fp = score.events(r, p, d)
    assert count == 1 and len(lift) == 1
    assert fp == Folio((p[1], p[2], p[0])).fingerprint
    for k, value in (
        ("cells", [0, 2]),
        ("action", "draw"),
        ("binary32", f32(3)),
        ("begin", 1),
        ("end", 4),
        ("origin", dict(section="source", first=0, stop=2)),
    ):
        bad = deepcopy(r)
        bad["events"][1][k] = value
        with pytest.raises(AssertionError):
            score.events(bad, p, d)
    for k, value in (
        ("size", 2),
        ("stop", "limit"),
        ("lifted", []),
        ("input", [2, 2, 2]),
        ("ledger", [2, 1, 0]),
    ):
        with pytest.raises(AssertionError):
            score.events({**r, k: value}, p, d)
    with pytest.raises(AssertionError):
        score.events(r, p, set())


def test_wire_or_pixel_change_blocks_transfer():
    with pytest.raises(ValueError, match="Malformed glyph rectangle"):
        score.pixels([128, 128, ""])
    for ids in [[True], [-1], [2], [0.0], [None]]:
        with pytest.raises(AssertionError):
            score.sequence_ids(ids, 2)
