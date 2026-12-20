"""Check local catalogue pixels, drawing selection and the full transport path."""

from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import sys

from PIL import Image
import numpy as np

from radial.ilm.tokens import lexicon
from radial.stream_shelf import file_hash
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import characters as ch, volume as v
from . import characters as build

HEADS = "水火木金土天地人日月"


def from_archive(folder, old, archive):
    # Read each original by its own source identity. Verify the physical row
    # used for every address. The two source stores have opposite polarities.
    import pyarrow.parquet as pq

    for path in sorted((folder / "glyphs").glob("evobc_*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, use_threads=False
        ):
            for r in batch.to_pylist():
                yield (
                    r["char"],
                    r["stage"],
                    "glyphs/" + path.name,
                    r["glyph_id"],
                    r["source"],
                    r["bits"],
                )
    import torch

    art = torch.load(archive, weights_only=True, map_location="cpu")["pixels"]
    for r in json.loads((old / "train.json").read_bytes()):
        for g in r["glyphs"]:
            i = g["raster_index"]
            pixels = art[i].numpy()
            black = (pixels == 0).astype(np.uint8)
            yield (
                r["char"],
                g["stage"],
                "Hanziyuan",
                r["entry_id"],
                i,
                np.packbits(black).tobytes(),
            )


def best(originals):
    # Independent pairwise set intersections for the ten named examples.
    masks = [int.from_bytes(b, "big") for b in originals]
    sizes = [m.bit_count() for m in masks]
    quality = [
        math.fsum(
            (m & n).bit_count() / math.sqrt(w * h)
            for n, h in zip(masks, sizes, strict=True)
        )
        for m, w in zip(masks, sizes, strict=True)
    ]
    return quality.index(max(quality))


def verify_pictures(b, raw):
    expected = {}
    stages = Counter()
    for (h,) in b.extra.db.execute("SELECT name FROM pages ORDER BY name"):
        p = b.lookup(h)
        assert p and p.head == h
        for item in p.pictures:
            loc = item["location"]
            source = item["source"]
            if source == "Hanziyuan":
                k = loc["entry"], loc["index"]
            else:
                k = loc["glyph"], loc["source"]
            key = (h, item["stage"])
            assert key not in expected
            expected[key] = (source, k, item)
            stages[item["stage"]] += 1
    stream = Counter()
    checked = set()
    samples = defaultdict(list)
    for h, stage, source, u, i, bits in raw:
        key = h, stage
        if key not in expected:
            continue
        want, k, row = expected[key]
        if not any(bits) or not any(x != 255 for x in bits):
            continue
        if want != source:
            assert source == "Hanziyuan"
            continue
        if h in HEADS:
            samples[key].append(bits)
        num = stream[key]
        stream[key] += 1
        if num != row["choice"]:
            continue
        assert (
            key not in checked
            and k == (u, i)
            and row["sha"] == sha256(bits).hexdigest()
        )
        with Image.open(BytesIO(b.picture(row))) as image:
            assert image.mode == "1"
            assert bytes(x ^ 255 for x in image.tobytes()) == bits
        checked.add(key)
    assert checked == set(expected)
    for key, (_, _, row) in expected.items():
        assert stream[key] == row["variants"]
        if key in samples:
            assert (
                len(samples[key]) == stream[key] and best(samples[key]) == row["choice"]
            )
    return dict(total=len(checked), by_stage=dict(stages), cosine_replay=len(samples))


def transport(b):
    joint = lexicon()
    records = []
    for h in HEADS:
        p = b.lookup(h)
        assert p.head == h
        table, omitted = v.table(b, p)
        page, boxes = table.render()
        rows = table.rows
        bits = []
        for item in p.pictures:
            row = next(
                x for x in rows if any(k["field"] == item["stage"] for k in x.addresses)
            )
            with Image.open(BytesIO(b.picture(item))) as im:
                assert row.ink == v.Glyph.from_image(im)
            bits.append(row.ink.digest)
        for row, box in zip(rows, boxes, strict=True):
            assert v.Glyph.from_image(page.crop(box)) == row.ink
        packet, original = table.transmit([r.ink for r in rows])
        confirm = Carrier.receive(joint, packet.payload)
        assert confirm.ink == packet.ink
        assert (
            tuple(table.receive(m) for m in confirm.ink.cells)
            == original
            == tuple(range(1, len(rows) + 1))
        )
        assert table.receive(None) == 0
        records.append(
            dict(
                heading=h,
                prior_present=bool(b.regular.lookup(h)),
                stages=[x["stage"] for x in p.pictures],
                other=[r.field for r in rows if r.field not in v.STAGES],
                missing=sorted(omitted),
                rectangles=len(rows),
                source_ink=bits,
                packet=sha256(packet.payload).hexdigest(),
            )
        )
    return records


def check(pin):
    if not __debug__:
        raise ValueError("Use an assertion-enabled interpreter")
    folder, old, archive, pins = build.verified()
    record = json.loads((ch.ROOT / "edition.json").read_bytes())
    assert record["sources"] == pins and file_hash(ch.ROOT / "edition.json") == pin
    with closing(ch.Characters.open(v.library(), pin)) as book:
        pictures = verify_pictures(book, from_archive(folder, old, archive))
        records = transport(book)
    assert pictures["total"] == record["illustrations_checked"]
    return dict(
        edition=pin,
        scope="source and transport only, no model scores",
        measurement=record,
        pictures=pictures,
        examples=records,
        bindings={
            str(p): file_hash(p)
            for p in (
                build.PROTOCOL,
                Path("research/visual_library/characters.py"),
                Path("research/visual_library/check_characters.py"),
                Path("equisymbol/visual_dialogue/characters.py"),
                Path("equisymbol/visual_dialogue/volume.py"),
                Path("radial/stream_shelf.py"),
                Path("evidence/stream-v1/shelf/fit.json"),
            )
        },
    )


if __name__ == "__main__":
    report = check(sys.argv[1])
    out = build.PROTOCOL.with_name("characters.json")
    raw = (
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()
    if out.exists():
        if out.read_bytes() != raw:
            raise ValueError("The audited edition differs from this machine’s build")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print(
        file_hash(out),
        report["pictures"],
        sum(r["rectangles"] for r in report["examples"]),
    )
