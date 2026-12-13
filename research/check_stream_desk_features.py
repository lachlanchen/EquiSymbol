"""Check actual downloads against the previous camera, editor and illustrated results."""

from pathlib import Path
from time import perf_counter
from PIL import Image
from research.check_stream_facsimile_desk import (
    STUDIO,
    Joint,
    Alphabet,
    Spellings,
    Tiles,
    StreamCodec,
    loads,
    read,
    sha,
    write,
    EVIDENCE,
)
from radial.stream_desk_features import load
from radial.stream_folio import Glyph
from research.emit_stream_inline import cpu, receipt

OUT = EVIDENCE / "desk" / "reading-room"
CODE = [
    "radial/stream_desk.py",
    "radial/stream_desk_features.py",
    "radial/stream_feature_bridge.py",
    "radial/desk/index.html",
    "radial/desk/desk.js",
    "radial/desk/desk.css",
]


def main():
    start = perf_counter()
    cg = cpu()
    target = OUT / "intercept.json"
    assert __debug__ and not target.exists()
    j = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    reader = load(Path("."))
    old = read(OUT.parent / "camera.json")["checks"]
    drawing = read(OUT.parent / "browser.json")
    b = read(OUT.parent / "reading.json")["files"]
    files = {
        "clay": old["clay2"]["download"],
        "ink": old["print2"]["download"],
        "bone": old["bone"]["download"],
        "uncoded": b["uncoded.eqg"],
        "drawing": drawing["mixed_file"],
        "mountain": "3a3fcf4c5d132dd2276684a13c0b370923b07d84fb1ddf3ece36a067d4a8baaa",
    }
    rows = {}
    for k, h in files.items():
        mixed = k == "drawing"
        name = {"mountain": "mountain-checked", "drawing": "replay/mixed"}.get(k, "middle-" + k)
        single = {"mountain": "mountain-native", "drawing": "drawing-layer"}.get(k, "middle-" + k)
        source = STUDIO / (name + ".eqg")
        assert sha(source) == h
        decoded = j.read(loads(source.read_bytes(), j))
        assert not any(any(e) for e in decoded.errors)
        surface = decoded.cells
        i = decoded.objects[0][0]
        raster = surface.cells[i]
        f = STUDIO / (single + ".eqv")
        raw = f.read_bytes()
        seen, view = reader.inspect(raw)
        assert seen.to_bytes() == raw and seen.glyph.digest == raster.digest
        assert seen.changed is None
        if mixed:
            assert drawing["shape"] == raster.digest and view.reading.text is None
        else:
            with Image.open(STUDIO / (single + ".png")) as png:
                assert Glyph.from_image(png).digest == raster.digest
        check = reader.convey(surface)
        assert check.at(i) == raw and check.restored.fingerprint == surface.fingerprint
        rows[k] = dict(
            cells=len(surface),
            pictures=len(decoded.objects),
            slot=i,
            eqg=h,
            eqv=sha(f),
            original=raster.digest,
            bytes=len(raw),
            activation=len(seen.field),
            accepted=view.reading.text is not None,
        )
    original, edited, restored = [
        (STUDIO / ("mountain-" + k + ".eqv")).read_bytes() for k in ("native", "altered", "reverted")
    ]
    assert original == restored and original != edited
    assert reader.inspect(original)[1].reading.text == "山"
    assert reader.inspect(original, change=True, value="水")[0].to_bytes() == edited
    assert reader.inspect(edited, change=True, value=None)[0].to_bytes() == original
    assert (
        reader.inspect(edited)[1].reading.text == "水" and reader.inspect(edited)[1].changed is not None
    )
    assert sha(STUDIO / "mountain-verified.png") == sha(STUDIO / "mountain-native.png")
    assert sha(OUT / "drawing-layer.png") == sha(STUDIO / "drawing-layer.png")
    assert sha(OUT / "drawing-layer.eqv") == rows["drawing"]["eqv"]
    write(
        target,
        dict(
            sources=files,
            code={p: sha(p) for p in CODE},
            program=sha(__file__),
            shelf=sha(OUT / "index.json"),
            rows=rows,
            screenshot=sha(OUT / "drawing-layer.png"),
            changed=sha(STUDIO / "mountain-altered.eqv"),
            undo=sha(STUDIO / "mountain-reverted.eqv"),
            reimport_png=sha(STUDIO / "mountain-verified.png"),
            cost=receipt(cg, start),
        ),
    )
    print(sha(target), len(rows), flush=True)


if __name__ == "__main__":
    main()
