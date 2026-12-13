"""Unknown drawings remain available even for repeated and empty answers."""

from base64 import b64encode
from types import SimpleNamespace
from dataclasses import replace
import json
import numpy as np
from PIL import Image
import pytest
from radial.stream_search import Glyph, Folio, native, dumps, loads, Reading, pack_bank, write
from radial.stream_search_desk import request
from research.verify_stream_port import units, compare, SCALE


@pytest.fixture
def triplet():
    sign = Glyph.from_image(Image.new("RGBA", (7, 6), (15, 13, 81, 0)))
    alt = Glyph.from_image(Image.new("RGBA", (7, 6), (15, 13, 81, 1)))
    return Folio((sign, alt, replace(sign, text="字", line=2)))


def test_preserve_identity_without_renaming(triplet):
    index, records, positions = pack_bank(triplet)
    assert len(index) == 2 and list(records) == list(triplet.cells[:2]) and positions == [0, 1, 0]
    for bad in [Folio(()), Folio(triplet.cells * 342)]:
        with pytest.raises(ValueError):
            pack_bank(bad)


def test_binary_margin_and_tie():
    a = units(np.nextafter(np.float32(0), np.float32(1)))
    assert a == 1 and units(1.0) == SCALE
    assert compare(-2, -1, 0) == (2, 1, True, True)
    # Same decision is possible without a strict certificate.
    assert compare(0, 0, 0) == (0, 0, False, True)
    assert compare(-1, 0, 0) == (1, 1, False, False)
    with pytest.raises(ValueError):
        units(0.1)


@pytest.mark.parametrize("offsets", [(), (0, 2)])
def test_export(tmp_path, offsets, triplet):
    j = native()
    folder = tmp_path / "output"
    reading = Reading(
        "other",
        "contextual",
        triplet.cells[0],
        triplet.fingerprint,
        offsets,
        triplet.take(offsets),
        0.0,
        tuple(1.0 if i in offsets else -1.0 for i in range(3)),
    )
    write(folder, j, triplet, [], reading)
    assert (
        j.read(loads((folder / "answer.eqg").read_bytes(), j)).cells.strip_labels()
        == triplet.take(offsets).strip_labels()
    )
    assert len(list(folder.glob("[0-9]*.png"))) == len(offsets)
    assert json.loads((folder / "result.json").read_bytes())["positions"] == list(offsets)


def test_private_page_and_cue_guards(triplet):
    j = native()
    page = triplet.strip_labels()
    wire = b64encode(dumps(j.encode(page))).decode()
    desk = SimpleNamespace(search=object(), manuscript=SimpleNamespace(joint=j))
    obj = dict(page=wire, page_fingerprint=page.fingerprint)
    one = request(desk, {**obj, "op": "take-sign", "position": 2})
    assert one["fingerprint"] == page.take([0]).fingerprint
    with pytest.raises(ValueError):
        request(desk, {**obj, "page_fingerprint": "old", "op": "take-sign", "position": 0})
    for cue in ({"at": True}, {"at": -1}, {"glyph": wire}, {"type": "一", "at": 1}, {"type": None}):
        with pytest.raises(ValueError):
            request(desk, {**obj, "op": "find-sign", "cue": cue})
