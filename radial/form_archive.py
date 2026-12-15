"""Prepare private pictures for a second edition of the illustrated reader.

Only the aggregate receipt is suitable for a public repository. Material never
enters the public HTML or the comparison's request and response records.
"""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import base64
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from . import form_ink as ink
from .form_material import ROOT, BASE, DATA, SOURCES, b64, sha, read, types

PROTOCOL = "563137427d16d40b5bb4078aed6607d142361e570db7b9a53e6bb6b178bcc606"
RESERVED = "7c6f3d4d489979b0ca4227275a9b14071ab80a1a39723449d86790af10b061de"
LOCAL = DATA / "archive"
PUBLIC = BASE / "archive"
INDEX = PUBLIC / "index.json"
VOLUME = LOCAL / "private.json"
NOTE = PUBLIC / "descriptors.json"
DESCRIPTORS = LOCAL / "features.i8"
FILENAME = LOCAL / "EquiSymbol-Archive.html"
ARCHIVES = {"evobc": "EVOBC", "obimd": "OBIMD", "hanziyuan": "Hanziyuan"}


def unpacked(x):
    v = gzip.decompress(base64.b64decode(x["data"], validate=True))
    if len(v) != x["bytes"] or sha(v) != x["sha"]:
        raise ValueError("Corrupt page")
    return v


def prints(font):
    cells = unpacked(font["tiles"])
    if len(cells) != len(font["chars"]) * 1024:
        raise ValueError("Incomplete print bank")
    return {t: cells[i * 1024 : (i + 1) * 1024] for i, t in enumerate(font["chars"])}


def lookup(rows, font, aliases=True):
    values = prints(font)
    return ink.Directory(
        (i, values[n])
        for i, page in enumerate(rows)
        for n in ([page["head"]] + (page["names"] if aliases else []))
        if n in values
    )


def read_mark(v, item):
    length = item["size"]
    side = {128: 32, 512: 64}[length]
    k = item["offset"]
    if k < 0 or k + length > len(v):
        raise ValueError("Outside the book")
    original = v[k : k + length]
    if sha(original) != item["sha"]:
        raise ValueError("Original mark changed")
    # Use the actual one-bit stored raster. Its carrier has white paper.
    bits = np.unpackbits(np.frombuffer(original, np.uint8))
    plane = (255 - 255 * bits).astype(np.uint8).tobytes()
    buf = BytesIO()
    im = Image.frombytes("1", (side, side), bytes(t ^ 255 for t in original))
    im.save(buf, format="PNG")
    data = buf.getvalue()
    with Image.open(BytesIO(data)) as opening:
        if opening.size != (side, side) or opening.convert("L").tobytes() != plane:
            raise ValueError("PNG readback differs")
    return data, side, sha(plane)


def build():
    from research import render_chronicle as unicode
    from research.chronicle_sources import save

    start = perf_counter()
    read(PUBLIC / "plan.md", PROTOCOL)
    meta = json.loads(read(BASE / "reservation.json", RESERVED))
    legacy = meta["legacy"]
    entries = json.loads(read(DATA / "illustrated.json", legacy["sha256"]))
    blob = read(DATA.parents[1] / "heritage/fit.bits", legacy["tiles"])
    table, lic = unicode.read_unihan()
    heads = {e["head"] for e in entries}
    assert len(entries) == len(heads) == legacy["titles"] == 12328
    alt = unicode.aliases(table, heads)
    # Keep storage order and all missing slots.
    rows = []
    art = {}
    refs = []
    for entry in entries:
        head = entry["head"]
        fields = []
        for stage in ink.NAMES:
            it = entry["slots"].get(stage)
            if it is None:
                fields.append(None)
                continue
            assert it["c"] == head and it["stage"] == stage
            raw, side, raster = read_mark(blob, it)
            h = sha(raw)
            if h in art:
                raise ValueError("Shared digital plate")
            fields.append(len(refs))
            refs.append(
                dict(
                    png=h,
                    side=side,
                    raster=raster,
                    collection=ARCHIVES[it["source"]],
                    record=it["link"],
                    bit_sha256=it["sha"],
                    offset=it["offset"],
                    bytes=it["size"],
                )
            )
            art[h] = b64(raw)
        assert any(k is not None for k in fields)
        rows.append(
            dict(
                head=head,
                names=alt[head],
                fields=fields,
                pron=table[head].get("kMandarin", ""),
                meaning=table[head].get("kDefinition", ""),
            )
        )
    assert Counter(t["collection"] for t in refs) == {
        ARCHIVES[k]: v for k, v in legacy["from_source"].items()
    }
    assert len(art) == len(refs) == len({r["raster"] for r in refs}) == 21943
    print("addressed raster check", len(art), round(perf_counter() - start, 3), flush=True)
    fonts = types([dict(head=row["head"], aliases=row["names"]) for row in rows])
    codes = set(fonts["chars"])
    for entry in entries:
        assert entry["printed"] == (entry["head"] in codes)
    first = lookup(rows, fonts, False)
    also = lookup(rows, fonts)
    authorized = set(c for r in rows for c in r["names"])
    assert not authorized.intersection(heads)
    counts = dict(
        entries=len(rows),
        supported=sum(h in codes for h in heads),
        missing=len(heads - codes),
        primary_ink=len(first.values),
        ambiguous_primary=len(first.ambiguous),
        extra=len(authorized),
        printed_extra=len(authorized & codes),
        all_ink=len(also.values),
        ambiguous_all=len(also.ambiguous),
        displayed=len(set(also.values.values())),
        glyphs=len(codes),
        book=legacy["from_source"],
        sources=len(art),
        widths=Counter(r["side"] for r in refs),
        periods=Counter(sum(i is not None for i in r["fields"]) for r in rows),
        readings=sum(bool(r["pron"]) for r in rows),
        glosses=sum(bool(r["meaning"]) for r in rows),
    )
    assert counts["supported"] == legacy["primary_print"]
    texts = [
        "Private archive. The original image collections have separate terms. Keep the images local.",
        "Unihan 17.0.0\n" + lic.decode(),
    ]
    for name in SOURCES:
        texts.append(name + "\n" + (Path("/usr/share/doc") / name / "copyright").read_text())
    resources = dict(
        font=fonts,
        book=dict(rows=rows, art=art, refs=refs),
        labels=ink.TITLES,
        notice="\n\n".join(texts),
        receipt=RESERVED,
        archive=True,
    )
    raw = json.dumps(resources, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    LOCAL.mkdir(mode=0o700, parents=True, exist_ok=True)
    if VOLUME.exists():
        read(VOLUME, sha(raw))
    else:
        scratch = LOCAL / "building"
        with scratch.open("xb") as f:
            f.write(raw)
        scratch.replace(VOLUME)
    print(counts, flush=True)
    before = dict(
        protocol=PROTOCOL,
        reservation=RESERVED,
        tiles=legacy["tiles"],
        headings=legacy["sha256"],
        module=sha(Path(__file__).read_bytes()),
        ink=sha((ROOT / "radial/form_ink.py").read_bytes()),
        unihan=unicode.UNI,
        license=unicode.LICENSE,
        fonts=fonts["fonts"],
        counts=counts,
        volume=sha(raw),
        bytes=len(raw),
    )
    if INDEX.exists():
        old = json.loads(INDEX.read_bytes())
        if any(before[k] != old[k] for k in before if k != "counts") or old["counts"] != json.loads(
            json.dumps(counts)
        ):
            raise ValueError("Refusing to replace archive")
    else:
        save(INDEX, dict(**before, seconds=perf_counter() - start))
    print("index", sha(INDEX.read_bytes()), flush=True)


def material(pin):
    meta = json.loads(read(INDEX, pin))
    if meta["protocol"] != PROTOCOL or meta["reservation"] != RESERVED:
        raise ValueError("Expected registered edition")
    return json.loads(read(VOLUME, meta["volume"]))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("Run the registered archive build")
    os.umask(0o077)
    build()
