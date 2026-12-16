"""Keep the physical transport test separate from the study's held-out pages."""

import itertools
from PIL import Image
import numpy as np
import pytest

from radial.stream_folio import Glyph
from research.glyph_law.student.layout import collect, score


def test_native_frame_token_stream():
    layer = collect.layout.LineInput()
    message = "Where are the stones?\n石从哪里来？"
    controls, f = collect.input_controls(layer, message)
    assert {p.working.fingerprint for p in controls.values()} == {controls["typed"].working.fingerprint}
    assert collect.decode(collect.encode(f)) == f
    assert all(t is None for item in controls.values() for t in item.working.doc.readings)


def test_independent_cuts_only():
    im = Image.new("RGB", (40, 60), "white")
    im.putpixel((3, 3), (32, 5, 4))
    raw = Glyph.from_image(im.crop((0, 0, 9, 9)))
    sign = Glyph.from_image(im.crop((10, 10, 12, 12)))
    marker = Glyph.from_image(im.crop((3, 3, 6, 6)))
    meta = [
        dict(row=r, source=i, slot=k, rect=[0, 0, 9, 9])
        for i, (r, k) in enumerate([(0, 0), (0, None), (4, 0)])
    ]

    def expected(view):
        return score.expected_view(meta, im, [sign], marker, view).cells

    assert expected("cuts") == (raw, raw, marker, raw)
    assert expected("lines") == (sign, raw, marker, sign)
    assert expected("flat") == (sign, raw, sign)
    meta[-1]["source"] = 22
    with pytest.raises(AssertionError):
        expected("lines")


def test_input_edit():
    for x, y in itertools.product(["", "A", "AAA", "ALPHA", "APLHA"], repeat=2):
        d = score.distance(x, y)
        assert d == score.distance(y, x)
        assert (d == 0) == (x == y) and abs(len(x) - len(y)) <= d <= max(len(x), len(y))
    assert score.distance("book", "books") == 1
    assert score.distance("好", "孑") == 1


def study():
    rows = []
    for i, (corpus, j, lang) in enumerate(itertools.product(("opus", "flores"), range(8), ("en", "zh"))):
        delta = 0.04 if lang == "en" else -0.04
        views = dict(flat=dict(chrf=0.25), lines=dict(chrf=0.25 + delta))
        rows.append(
            dict(
                id=str(i),
                pair=(corpus, j),
                language=lang,
                corpus=corpus,
                prints={f: dict(views=views) for f in collect.FACES},
            )
        )
    return rows


def test_preserve_paired_bootstrap():
    r = study()
    a = score.estimates(r)
    np.testing.assert_allclose(a["interval"], [0.0, 0.0], atol=1e-15)
    assert not a["favorable"]
    for row in r:
        row["prints"]["Serif"]["views"] = dict(flat=dict(chrf=0.25), lines=dict(chrf=0.5))
    b = score.estimates(r)
    assert b["favorable"]
    np.testing.assert_allclose(b["interval"], [0.125, 0.125], atol=1e-15)
    r[-1]["language"] = "en"
    with pytest.raises(ValueError, match="Repeated"):
        score.estimates(r)


def test_failure_cost():
    assert score.observed({"failure": "empty"}, None) is None
    report = score.measurement("id", None, None, None, None, None)
    assert report["failed"] and report["chrf"] == 0 and report["ended"] == 0


def test_protocol_fonts():
    assert collect.bindings()
    faces = dict(collect.typefaces())
    for name, face in faces.items():
        payload, missing = collect.print_page("Lines in two languages\n风过群山", *face)
        assert not missing and collect.photo(payload).height > 64
        assert collect.digest(payload) == collect.digest(
            collect.print_page("Lines in two languages\n风过群山", *face)[0]
        )
