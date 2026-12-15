from PIL import Image
from io import BytesIO
from radial.ilm import spacing, paper
from radial.build_address import specimen
from research.check_ilm_spacing import accuracy
from radial.stream_folio import Folio, Glyph
import numpy as np
import pytest
import json
import subprocess


def detector(rows, period, strength):
    code = (
        spacing.source()
        + """
const x=JSON.parse(require("fs").readFileSync(0));
const profile=new Float64Array(600);
x.rows.forEach(i=>profile.fill(12,i,i+9));
console.log(JSON.stringify(LineSpacing.estimate({profile,pitch:x.period,strength:x.strength})));
"""
    )
    return json.loads(
        subprocess.check_output(
            ["node", "-e", code],
            input=json.dumps(dict(rows=rows, period=period, strength=strength)).encode(),
        )
    )


def test_minimum_evidence():
    rows = [10, 30, 50, 70, 100, 120, 140]
    assert detector(rows, 44, 0.32)["adopted"] == 20
    assert not detector(rows[:-1], 44, 0.32)["trigger"]
    assert not detector(rows, 43, 0.4)["trigger"]
    assert not detector(rows, 100, 0.31)["trigger"]
    assert not detector([10, 30, 70, 130, 210, 310, 450], 310, 0.8)["trigger"]


def test_full_layout():
    im = Image.open(BytesIO(specimen()[0])).convert("RGBA")
    dual = spacing.analyze(im, both=True)
    assert dual.prior.bands == paper.scan_image(im).bands
    assert dual.spacing["trigger"] and 31 < dual.spacing["local"] < 49
    assert sum(len(row[0]) for row in dual.layout.bands) > 14
    assert dual.layout.stream().visual == spacing.SpacedInput().stream(im).visual


def test_stream_shortcuts():
    ink = Folio((Glyph(5, 4, bytes(range(80))),))
    layer = spacing.SpacedInput()
    assert layer.stream(ink.framed()).visual == ink
    with pytest.raises(ValueError):
        layer.scan(ink.framed())
    with pytest.raises(ValueError):
        spacing.analyze(Image.new("L", (4, 4)))


def test_nonexclusive_marks():
    c = np.asarray([[3, 3], [7, 2], [19, 20]])
    assert accuracy(c, [(1, 1, 4, 4), (2, 1, 9, 5)]) == dict(
        centres=3, cuts=2, unique=1, also_merged=1, merged_only=1, missing=1, blank=0, multiple=1
    )
