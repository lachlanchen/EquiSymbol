"""Compare three original browser downloads to each other and to the private page archive."""

from pathlib import Path
import gzip
import hashlib
import json
import sys
from PIL import Image
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_exchange import loads
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_engine import HERE

FROZEN = "470af44983816d600a659a89a8e8465982007829a02245a861e5d285f643a86f"
SOURCE = "954b9afbe78077d24201d09ea39af1602f3697f4d429a443199ba89d8d577349"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(directory):
    public = HERE / "evidence/stream-v1/inline/contrast"
    private = HERE / ".local/stream-v1/inline/contrast"
    seal = (public / "freeze.json").read_bytes()
    ledger = private / "new.jsonl.gz"
    assert digest(seal) == FROZEN and digest(ledger.read_bytes()) == json.loads(seal)["files"]["new"]
    with gzip.open(ledger) as f:
        row = json.loads(next(f))
    path = private / "books" / (SOURCE + ".png")
    assert digest(path.read_bytes()) == row["source"] == SOURCE
    with Image.open(path) as f:
        page = f.convert("RGBA")
    joint = Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(HERE / "models/glyph-stream/bytes.json")
        )
    )
    results = {}
    packets = {}
    for k in ("cuts", "inline", "only"):
        raw = (directory / ("check-" + k + ".eqg")).read_bytes()
        reading = joint.read(loads(raw, joint))
        packets[k] = reading.cells
        results[k] = dict(
            sha=digest(raw),
            bytes=len(raw),
            cells=len(reading.cells),
            objects=len(reading.objects),
            fingerprint=reading.cells.fingerprint,
        )
    originals = [c for c in packets["inline"].cells if c.text is None]
    assert originals and tuple(originals) == packets["only"].cells
    # Detector order is an independent diagnostic. Combine places each cut at the
    # closest OCR position, which can move an overlapping box to another line.
    marks = row["arms"]["contrast"]["marks"]
    ranks = []
    for c in originals:
        hits = [
            i
            for i, m in enumerate(marks)
            if page.crop(m["box"]).size == (c.width, c.height)
            and c.rgba == page.crop(m["box"]).tobytes()
        ]
        if len(hits) != 1:
            raise AssertionError("missing or ambiguous source rectangle")
        ranks.append(hits[0])
    assert sorted(ranks) == list(range(len(marks)))
    return dict(
        files=results,
        original=SOURCE,
        reference=FROZEN,
        rectangles=len(originals),
        detector_indices_in_stream=ranks,
        order_preserved=ranks == list(range(len(marks))),
        paths={
            name: digest((HERE / name).read_bytes())
            for name in [
                "radial/stream_sight.py",
                "radial/stream_desk.py",
                "radial/desk/desk.js",
                "radial/desk/desk.css",
                "radial/desk/index.html",
                "research/check_stream_sight.py",
            ]
        },
    )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
