"""Glyph-stream compatibility without an OCR label or image normalisation step."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from radial.stream_folio import Glyph, Folio
from radial.stream_ink_sheet import _HEAD, _reference, sheet, unpack

OFFLINE = Path("radial/offline")
CPP = "const BookCarrierHead=" + json.dumps(_HEAD.decode()) + ";\n"
CPP += "\n".join((OFFLINE / name).read_text() for name in ("frame.js", "core.js", "book_sheet.js"))
CPP += '\nconst data=require("fs").readFileSync(0);\n'


def draw(w, h, seed, grey=False):
    a = np.random.default_rng(seed).integers(256, size=(h, w, 4), dtype=np.uint8)
    if grey:
        a[:, :, 1:3] = a[:, :, :1]
        a[:, :, 3] = 255
        a[:, :4] = 255
    return Glyph(w, h, a.tobytes())


def run(source, data):
    return subprocess.check_output(["node", "-e", CPP + source], input=data)


def test_all_dimensions_match_the_native_carrier():
    rows = run(
        """for(let w=1;w<=128;w++)for(let h=1;h<=128;h++){
        const g=PocketFrame.rgba(w,h);g.rgba[3]=20;
        console.log(PocketSheet.reference(0,g));
    }""",
        b"",
    ).splitlines()
    assert len(rows) == 128 * 128
    for i, line in enumerate(rows):
        w, h = i // 128 + 1, i % 128 + 1
        assert line == _reference(0, Glyph(w, h, bytes([255, 255, 255, 20]) + bytes(4 * w * h - 4)))


@pytest.mark.parametrize("n", [1, 2, 1080, 8192])
def test_bidirectional_pixels_and_order(n):
    bank = (
        draw(32, 32, 320),
        draw(32, 32, 281, True),
        draw(5, 67, 249),
        draw(1, 1, 673),
        draw(78, 3, 123),
        Glyph(32, 32, b"\xff" * (32 * 32 * 4)),
    )
    page = Folio(tuple(bank[(j + 6) % len(bank)] for j in range(n)))
    original = sheet(page)
    exported = run(
        """(async()=>{
       const a=await PocketSheet.read(new Blob([data]));
       const file=await PocketSheet.sheet(a);
       const b=await PocketSheet.read(new Blob([file]));
       process.stdout.write(file);
    })();""",
        original,
    )
    got = unpack(exported)
    assert got.fingerprint == page.fingerprint
    assert all(
        (u.width, u.height, u.rgba) == (v.width, v.height, v.rgba)
        for u, v in zip(got.cells, page.cells, strict=True)
    )


def test_incomplete_and_modified_ink_are_rejected():
    doc = sheet(Folio((draw(10, 10, 3), draw(5, 61, 235)))).decode()
    malformed = [
        doc.replace("Original ink", "test"),
        doc[:-1],
        doc.replace('width="10"', 'width="1"'),
        doc.replace("#g1", "#g0"),
    ]
    assert (
        run(
            """(async()=>{
       let n=0;
       for(const item of JSON.parse(data.toString())){
         try{await PocketSheet.read(new Blob([item]));}catch{n++;}
       }
       console.log(n);
    })();""",
            json.dumps(malformed).encode(),
        ).strip()
        == b"4"
    )
