"""Authenticate every page, union repeated books and reserve visual transfer material.

The public inventory has addresses and counts. Reading order and character
boxes remain in the source file on the licensed machine. Test inference
loads only three columns, none a transcription.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import sys
import time
import unicodedata
import zipfile

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from research.acquire_stream_manuscripts import PROTOCOL, PUB, ROOT, verify, location
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

MANIFEST = PUB / "inventory.json"
PAGES = ROOT / "sources.json"
PREVIOUS = PUB.parent / "roster.json"
ARCHIVE = "7d8807839d6f814baab12c6e10888e7570c4e7a0442be77da9bce76071dcc8b0"
SPLITS = ("train", "dev", "test")


def address(v):
    if isinstance(v, str):
        v = v.encode()
    return hashlib.sha256(v).hexdigest()


def text_key(s):
    z = "".join(unicodedata.normalize("NFKC", s).split())
    return address(z) if len(z) >= 32 else None


def rows(columns=None):
    data = pq.ParquetFile(location("han-nom"))
    assert data.metadata.num_rows == 334
    for batch in data.iter_batches(batch_size=12, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def open_page(blob):
    with Image.open(io.BytesIO(blob)) as pic:
        if (
            max(pic.size) > 8192
            or pic.width * pic.height > 12_000_000
            or getattr(pic, "n_frames", 1) != 1
        ):
            raise ValueError("unexpected image")
        return pic.convert("RGBA")


def fingerprint(image):
    return address(np.asarray(image.size, dtype="<u4").tobytes() + image.tobytes())


def split(values):
    names = {}

    def root(k):
        names.setdefault(k, k)
        while names[k] != k:
            names[k] = names[names[k]]
            k = names[k]
        return k

    seen = {}
    for entry in values:
        slug = entry["slug"]
        root(slug)
        for key in ("rgba", "text"):
            value = entry[key]
            if value is None:
                continue
            u = root(seen.setdefault((key, value), slug))
            v = root(slug)
            names[max(u, v)] = min(u, v)
    leaders = {s: root(s) for s in list(names)}
    order = sorted(set(leaders.values()), key=lambda k: address("stream-manuscript-group/1/" + k))
    n = len(order)
    n_test = max(4, n // 4) if n >= 12 else n
    n_dev = max(2, n // 6) if n >= 12 else 0
    cohorts = {
        key: ("test" if i < n_test else "dev" if i < n_test + n_dev else "train")
        for i, key in enumerate(order)
    }
    ink = {}
    entries = []
    for v in values:
        key = leaders[v["slug"]]
        ref = ink.setdefault(v["rgba"], v["row"])
        entries.append(
            dict(
                row=v["row"],
                source=v["source"],
                size=v["size"],
                rgba=v["rgba"],
                group=address("stream-manuscript-group/1/" + key),
                slug_digest=address(v["slug"]),
                split=cohorts[key],
                original=ref,
            )
        )
    return entries


def analyze(picture, row):
    boxes = Counter()
    w, h = picture.size
    cols = row["columns"]
    labels = row["chars"]

    def check_box(box, item):
        a, b, c, d = box
        boxes[item] += 1
        boxes[item + "_extent"] += int(a >= 0 and b >= 0 and c > a and d > b and c <= w and d <= h)
        boxes[item + "_wh"] += int(a >= 0 and b >= 0 and c > 0 and d > 0 and a + c <= w and b + d <= h)

    for region in cols:
        check_box(region["bbox_px"], "columns")
        boxes["kind_" + region["kind"]] += 1
    for g in labels:
        check_box(g["bbox_px"], "glyphs")
        t = g["text"] or ""
        boxes["uncertain"] += int(bool(g["uncertain"]))
        boxes["ids"] += int(bool(g["ids"]))
        boxes["notes"] += int(bool(g["note"]))
        boxes["scalar"] += int(len(t) == 1)
        boxes["scalar_high"] += int(len(t) == 1 and ord(t) > 65535)
        boxes["absent"] += int(not t)
        boxes["long"] += int(len(t) > 1)
        boxes["uncalibrated"] += int(g["confidence"] is None or not 0 <= g["confidence"] <= 1)
    offsets = [g["offset"] for g in labels]
    boxes["unique_offsets"] += int(len(set(offsets)) == len(offsets))
    boxes["ordered_offsets"] += int(offsets == sorted(offsets))
    boxes["annotated"] += int(len(labels) > 0)
    boxes["raw_text"] += int(bool(row.get("raw_text")))
    return boxes


def layout(excluded):
    summary = Counter()
    identities = set()
    with zipfile.ZipFile(location("layout")) as f:
        members = f.infolist()
        assert (
            len({m.filename for m in members}) == len(members) == 792
            and sum(m.file_size for m in members) < 2**30
        )
        records = [json.loads(raw) for raw in f.open("metadata.jsonl") if raw.strip()]
        assert {r["image"] for r in records} | {"metadata.jsonl"} == set(f.namelist()) and len(
            records
        ) == 791
        for r in records:
            raw = f.read(r["image"])
            page = open_page(raw)
            fp = fingerprint(page)
            summary["images"] += 1
            summary["file_overlap"] += int(address(raw) in excluded)
            summary["rgba_overlap"] += int(fp in excluded)
            identities.add(fp)
            for region in r["annotations"]:
                summary["regions"] += 1
                box = np.asarray(region["points"], dtype="f8")
                if box.shape != (4, 2) or not np.isfinite(box).all():
                    summary["irregular"] += 1
                    continue
                summary["outside"] += int((box < 0).any() or (box > np.asarray(page.size)).any())
                width, height = np.ptp(box, axis=0)
                summary["tall"] += int(height > width)
                summary["zero_extent"] += int(height <= 0 or width <= 0)
                summary["multiple"] += int(len(region.get("transcription") or "") > 1)
    summary["unique_images"] = len(identities)
    return dict(summary)


def run(pin):
    timer = time.perf_counter()
    cg = cpu()
    assert __debug__ and not MANIFEST.exists() and not PAGES.exists()
    assert pin == ARCHIVE
    verify(pin)
    ROOT.mkdir(exist_ok=True, parents=True)
    prior = read(PREVIOUS)
    old = {x["image"] for seq in prior["cases"].values() for x in seq}
    records = []
    private = []
    for n, row in enumerate(rows()):
        raw = row["image"]["bytes"]
        source = address(raw)
        pic = open_page(raw)
        assert pic.size == (row["width"], row["height"]) and row["slug"]
        assert source not in old
        records.append(
            dict(
                row=n,
                slug=row["slug"],
                source=source,
                size=list(pic.size),
                rgba=fingerprint(pic),
                text=text_key(row["raw_text"] or ""),
            )
        )
        private.append(dict(row=n, slug=row["slug"], page=row["page"], counts=analyze(pic, row)))
    values = split(records)
    assert len(values) == 334
    attrition = {}
    for part in SPLITS:
        ids = [v for v in values if v["split"] == part and v["row"] == v["original"]]
        tot = Counter()
        for v in ids:
            tot.update(private[v["row"]]["counts"])
        attrition[part] = dict(
            pages=len(ids),
            groups=len({v["group"] for v in ids}),
            slugs=len({v["slug_digest"] for v in ids}),
            **dict(tot),
        )
    print(
        "partitions",
        [(k, v["groups"], v["pages"], v.get("glyphs")) for k, v in attrition.items()],
        flush=True,
    )
    aux = layout(old | {r[k] for r in values for k in ("rgba", "source")})
    write(PAGES, private)
    write(
        MANIFEST,
        dict(
            protocol=PROTOCOL,
            program=sha(__file__),
            archive=pin,
            previous=sha(PREVIOUS),
            rows=len(values),
            slugs=len({v["slug_digest"] for v in values}),
            duplicates=sum(v["row"] != v["original"] for v in values),
            splits=attrition,
            assignment=values,
            ledger=sha(PAGES),
            layout=aux,
            cost=receipt(cg, timer),
        ),
    )
    certify(sha(MANIFEST))
    print("sealed", sha(MANIFEST))


def certify(pin):
    if not __debug__ or not pin or sha(MANIFEST) != pin:
        raise ValueError("page inventory pin")
    doc = read(MANIFEST)
    assert (doc["protocol"], doc["program"], doc["archive"], doc["ledger"]) == (
        PROTOCOL,
        sha(__file__),
        ARCHIVE,
        sha(PAGES),
    )
    assert doc["previous"] == sha(PREVIOUS)
    verify(ARCHIVE)
    assert doc["rows"] == len(doc["assignment"]) == 334
    return doc


def examples(pin, part, *, targets=False):
    if part not in SPLITS or (part == "test" and targets):
        raise ValueError("guarded labels")
    doc = certify(pin)
    columns = ["image", "width", "height"]
    if targets:
        columns += ["chars", "columns", "raw_text"]
    for r, v in zip(rows(columns), doc["assignment"], strict=True):
        if v["split"] != part or v["original"] != v["row"]:
            continue
        blob = r.pop("image")["bytes"]
        assert address(blob) == v["source"]
        yield v, blob, r


if __name__ == "__main__":
    run(*sys.argv[1:])
