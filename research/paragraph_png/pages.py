"""Decode every answer from the frozen printed notice cohort at both widths."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from equisymbol import paragraph_png as p
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.notice_lessons import study as study
from research.visual_dialogue import common as c

HERE = Path("research/paragraph_png")
PUB = c.BASE / "paragraph-png"
PLAN = "8119090bfb0e76b4233c962f716680915926e2a73aeb296b829998f72dae73af"
SMALL = "c9f4dd6b5e0afedea481e20c7b85c17a8983a7c8a597ce2aff89c8428693d2de"
OLD = c.BASE / "reopened-answers/desktop.eqg"
BOOK = "e638a4b8feb73d839ab50608bd663534c02d2b44996d8f3be10ff3aff82823c4"


def begin():
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 7 << 30
    c.check(PUB / "design.md", PLAN)
    c.check(OLD, BOOK)
    return t, c.pins(
        [
            PUB / "design.md",
            OLD,
            HERE / "pages.py",
            "equisymbol/paragraph_png.py",
            "equisymbol/visual_dialogue/ink_spacing.py",
            "equisymbol/visible_reply.py",
            "radial/stream_folio.py",
            "radial/stream_exchange.py",
            study.path("read"),
        ]
    )


def readback(blob, raw, run):
    recovered = p.load(blob)
    assert recovered.fingerprint == run.fingerprint
    assert Carrier.make(lexicon(), recovered).payload == raw
    # Inspect the physical PNG and six geometry values separately.
    # The production decoder also verifies the entire paper background.
    index = p._geometry(blob)
    sizes = []
    with Image.open(BytesIO(blob)) as im:
        for mark, cut in zip(
            run.cells, p.CUT.iter_unpack(index[p.INDEX.size :]), strict=True
        ):
            x, t, r, b, left, right = cut
            assert mark.height == b - t and mark.width == left + (r - x) + right
            full = Image.new("RGBA", (mark.width, mark.height), "white")
            full.paste(im.crop((x, t, r, b)), (left, 0))
            assert full.tobytes() == mark.rgba
            sizes.append((r - x) * mark.height)
    return sum(sizes)


def inspect(raw, *, browser=False):
    a = Carrier.receive(lexicon(), raw)
    assert not a.corrections
    canonical = raw
    if browser:
        # The older browser saves each bank image with a different zlib level.
        # The header, factors and all uncompressed channels must still match.
        from radial.stream_exchange import HEADER

        canonical = Carrier.make(lexicon(), a.ink).payload
        size = HEADER.size + HEADER.unpack_from(raw)[4]
        assert raw[:size] == canonical[:size]
    sizes = {}
    for k in p.CHOICES:
        image = p.dump(a.ink, k)
        crop = readback(image, canonical, a.ink)
        sizes[k] = dict(
            sha256=c.digest(image),
            bytes=len(image),
            index=len(p._geometry(image)) + 12,
            area=crop,
        )
    return dict(
        marks=len(a.ink),
        unidentified=len(a.unidentified),
        original_bytes=len(raw),
        canonical_bytes=len(canonical),
        canonical_sha256=c.digest(canonical),
        canonical_file=raw == canonical,
        area=sum(g.width * g.height for g in a.ink.cells),
        sheets=sizes,
    )


def main():
    t, bindings = begin()
    read = study.read("read", SMALL)
    assert read["verified"]
    old = inspect(OLD.read_bytes(), browser=True)
    assert old["unidentified"] == old["marks"] == 2
    start = perf_counter()
    record = sha256()
    data = []
    unique = set()
    indices = set()
    misses = 0
    with ZipFile(study.file(read, "replies.zip")) as z:
        for x in study.rows(read, "predictions.gz"):
            if x["view"] != "pictured":
                continue
            assert x["i"] not in indices
            indices.add(x["i"])
            if x["status"] != "ok":
                misses += 1
                continue
            digest = x["arms"]["small"]["answer"]
            raw = z.read(digest + ".eqg")
            assert c.digest(raw) == digest
            unique.add(digest)
            row = inspect(raw)
            data.append(row)
            record.update(bytes.fromhex(digest))
            for image in row["sheets"].values():
                record.update(bytes.fromhex(image["sha256"]))
            if len(data) % 500 == 0:
                print(len(data), flush=True)
    elapsed = perf_counter() - start
    assert indices == set(range(3809)) and len(data) + misses == 3809
    sizes = {}
    for k in p.CHOICES:
        sheets = [x["sheets"][k] for x in data]
        sizes[k] = dict(
            count=len(sheets),
            total_bytes=sum(x["bytes"] for x in sheets),
            median_bytes=median(x["bytes"] for x in sheets),
            max_bytes=max(x["bytes"] for x in sheets),
            index_bytes=sum(x["index"] for x in sheets),
            area=sum(x["area"] for x in sheets),
        )
    assert all(x["max_bytes"] <= 2 << 20 for x in sizes.values())
    pins = c.cost(t)
    assert pins["memory.swap.peak"] == "0" and pins["wall_s"] <= 2700
    result = dict(
        bindings=bindings,
        article=old,
        requests=len(indices),
        unreadable=misses,
        checked=len(data),
        unique=len(unique),
        marks=sum(r["marks"] for r in data),
        unknown=sum(r["unidentified"] for r in data),
        pixels=sum(r["area"] for r in data),
        checked_seconds=elapsed,
        eqg_bytes=sum(r["original_bytes"] for r in data),
        sheets=sizes,
        ordered_packet_and_layout_digests=record.hexdigest(),
        verified=True,
        cost=pins,
    )
    print(c.save(PUB / "pages.json", result), flush=True)


if __name__ == "__main__":
    main()
