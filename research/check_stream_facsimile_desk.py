"""Compare the actual browser downloads to the three independent camera ledgers.
The first registered example of each kind is used. No generation or retraining.
"""

from pathlib import Path
import gzip
import json
from PIL import Image, ImageOps
from safetensors.numpy import load_file
from radial.stream_actions import Alphabet, Spellings
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_codec import StreamCodec
from radial.stream_exchange import loads, dumps
from radial.stream_folio import Folio
from research.stream_legend import EVIDENCE, ROOT, read, sha, write

STUDIO = ROOT / "studio"
ANCHORS = {
    "rubbing": (
        "tracing/whole/replay/freeze",
        "ledger",
        "responses",
        "466a454d4bdb5180b61cdefe68e969e529edca37072b43e38674dafef9890ec2",
    ),
    "tablet": (
        "clay/material/cpu",
        "replay",
        "cpu",
        "47afff7641e39406a0fe951f7d6048e64dce40b5a50d9183d5df5cab7f7bc6cd",
    ),
    "print": (
        "ancient/routing/camera",
        "rows",
        "camera",
        "746118d973a8a3cabb2ab8392ce896ae650dbad5b1b39834ec2885e1c33e2366",
    ),
}


def first(kind):
    folder, field, stem, pin = ANCHORS[kind]
    receipt = EVIDENCE / (folder + ".json")
    assert sha(receipt) == pin
    h = read(receipt)[field]
    if kind == "tablet":
        repo = receipt.with_name("replay.json")
        assert sha(repo) == h
        h = read(repo)["decisions"]
    raw = (ROOT / folder).with_name(stem + ".jsonl.gz")
    assert sha(raw) == h
    with gzip.open(raw) as g:
        return json.loads(next(g))


def run():
    j = Joint(
        Alphabet.native(Spellings(Tiles.load()), StreamCodec.load("models/glyph-stream/bytes.json"))
    )
    records = {}

    def eqg(tag, expected=None):
        path = STUDIO / ("test-" + tag + ".eqg")
        binary = path.read_bytes()
        tape = loads(binary, j)
        result = j.read(tape)
        assert dumps(tape) == binary and not any(any(p) for p in result.errors)
        stream = result.cells
        if expected:
            assert stream.fingerprint == expected, (tag, stream.fingerprint, expected)
        frames = list(stream.pages())
        assert Folio.join(frames).fingerprint == stream.fingerprint
        assert all(c.text is None and c.suggested is None for c in stream.cells)
        records[tag] = dict(
            download=sha(path),
            bytes=len(binary),
            cells=len(stream),
            pages=len(frames),
            pixels=stream.fingerprint,
        )
        return stream.cells

    bone = first("rubbing")
    assert (
        len(eqg("bone", bone["original"]["fingerprint"]))
        == len(eqg("bone-supp", bone["prediction"]["fingerprint"]))
        == len(bone["rects"])
    )
    printed = first("print")
    eqg("print2", printed["columns"]["pixels"])
    sample = first("tablet")
    assert sample["key"] == "P334926"
    path = ROOT / "clay/photos" / (sample["key"] + ".jpg")
    with Image.open(path) as raw:
        picture = ImageOps.exif_transpose(raw).convert("RGBA")
    for cell, loc in zip(eqg("clay2"), sample["locations"], strict=True):
        region = picture.crop(tuple(loc[:4]))
        assert region.size == (cell.width, cell.height) and cell.rgba == region.tobytes()
    gallery = ROOT / "clay/reading/gallery/bank.safetensors"
    assert sha(gallery) == read(gallery.with_name("bank.json"))["payload"]
    bank = load_file(str(gallery))
    for cell, address in zip(eqg("clay-supp"), sample["classes"], strict=True):
        original = bank["image." + str(address - 1)]
        assert original.shape == (cell.height, cell.width, 4) and original.tobytes() == cell.rgba
    out = EVIDENCE / "desk/camera.json"
    write(
        out,
        dict(
            checks=records,
            ledger=ANCHORS,
            photo=sha(path),
            gallery=sha(gallery),
            scope="One first example of each material. Pixel and order parity, no recognition grade. Two initially empty browser captures were downloaded again.",
            source={
                str(p): sha(p)
                for p in map(
                    Path,
                    [
                        "radial/stream_facsimile.py",
                        "radial/stream_desk.py",
                        "radial/desk/desk.js",
                        "radial/desk/desk.css",
                        "radial/desk/index.html",
                        "research/check_stream_facsimile_desk.py",
                    ],
                )
            },
        ),
    )
    print(sha(out), {k: v["cells"] for k, v in records.items()})


if __name__ == "__main__":
    run()
