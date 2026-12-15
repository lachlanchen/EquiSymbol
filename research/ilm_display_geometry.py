"""Audit directed PDF cell labels independently of the camera, retaining the failed reference."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import subprocess
import pymupdf
import orjson
from pathlib import Path
import sys
from time import perf_counter
import fitz
import numpy as np
from PIL import Image, ImageDraw
from radial.ilm import baseline
from research import (
    ilm_biography_data as source,
    ilm_biography_optics as opt,
    audit_biography_optics as old,
)
from research.ilm_biography_data import check, sha, read, write, pack, unpack, code, bounds

HOME = source.HOME / "baseline"
PLAN = HOME / "protocol.md"
RECORD = HOME / "references.json"
FOLDER = source.ROOT_FOLDER / "baseline"
FIXED = FOLDER / "fit-rects.jsonl.gz"
REVIEW = FOLDER / "orientation.png"
KEYS = ("heading", "date")


# Repeated get_texttrace calls on this installation aborted under CPython
# 3.10. Use the wheel's stable ABI from an isolated 3.12 worker. The parent
# requests a single page at a time. Never transport the references to a model.
PYTHON = "/usr/bin/python3.12"
WORKER = """
import json,sys
sys.path.append(sys.argv[1])
import pymupdf
print(json.dumps([pymupdf.VersionBind,pymupdf.__file__]))
with pymupdf.open(sys.argv[2]) as doc:
    for msg in sys.stdin:
        i=int(msg)
        items=doc[i].get_texttrace()
        print(json.dumps([i,[c for s in items if s['type']==0 for c in s['chars'] if c[1]>=0]],allow_nan=False,separators=(',',':')))
"""


@contextmanager
def trace_document(path):
    lib = Path(pymupdf.__file__).resolve()
    command = [PYTHON, "-I", "-u", "-c", WORKER, str(lib.parents[1]), str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.PIPE) as child:
        version, name = json.loads(child.stdout.readline())
        check(version == fitz.VersionBind and Path(name).resolve() == lib, "same PyMuPDF")

        def load(index):
            child.stdin.write(f"{index}\n".encode())
            child.stdin.flush()
            page, rows = orjson.loads(child.stdout.readline())
            check(index == page, "drawing order")
            table = defaultdict(list)
            for u, gid, (x, y), rect in rows:
                table[u, round(x), round(y)].append((x, y, gid, tuple(rect)))
            return table

        try:
            yield load
        finally:
            child.stdin.close()
            check(child.wait(timeout=30) == 0, "trace helper")


def drawing(page):
    table = defaultdict(list)
    for item in page.get_texttrace():
        if item["type"] != 0:
            continue
        for u, gid, (x, y), rect in item["chars"]:
            if gid < 0:
                continue
            table[u, round(x), round(y)].append((x, y, gid, rect))
    return table


def anchor(records, char, origin, rotation, scale):
    x, y = origin
    hits = set()
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for u, v, gid, b in records.get((ord(char), round(x) + i, round(y) + j), ()):
                if max(abs(x - u), abs(y - v)) * scale < 0.1:
                    hits.add((u, v, gid, b))
    if len(hits) != 1:
        return None, len(hits)
    (a,) = hits
    return [scale * r for r in fitz.Rect(a[-1]) * rotation], 1


def rectify(page, entry, table, traces, stats):
    i, k = entry["line"]
    line = table[i]["lines"][k]
    rotation = page.rotation_matrix
    dx, dy = line["dir"]
    forward = (rotation.a * dx + rotation.c * dy, rotation.b * dx + rotation.d * dy)
    check(abs(forward[0] - 1) < 1e-5 and abs(forward[1]) < 1e-5, "horizontal display text")
    scale = 1600 / page.rect.width
    result = {**entry}
    full = [(c, s) for s in line["spans"] for c in s["chars"]]
    dt = range(*entry["year_offsets"])
    heading = range(*entry["heading_offsets"])
    check("".join(full[t][0]["c"] for t in dt) == entry["answer"], "source address")
    extras, display = [], {"heading": [], "date": []}
    differences = []
    for j, (c, s) in enumerate(full):
        letter = c["c"]
        if c.get("synthetic") or letter.isspace():
            continue
        origin = fitz.Point(c["origin"]) * rotation
        old = fitz.Rect(c["bbox"]) * rotation
        role = "date" if j in dt else "heading" if j in heading else None
        if old.is_empty:
            check(role is None, "labelled glyph width")
            continue
        box = baseline.cell(
            [v * scale for v in origin],
            old.width * scale,
            s["size"] * scale,
            s["ascender"],
            s["descender"],
            direction=forward,
        )
        if j not in dt:
            extras.append([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        if role:
            b, n = anchor(traces, letter, c["origin"], rotation, scale)
            stats[role + "_cells"] += 1
            if n == 1:
                dif = max(abs(z - v) for z, v in zip(box, b, strict=True))
                differences.append(dif)
                stats["outside"] += int(dif > 0.1)
            else:
                stats["unmatched" if n == 0 else "multiple"] += 1
            display[role].append(list(box))
    for role, boxes in display.items():
        check(len(boxes) == len(entry[role + "_cells"]), "subset unchanged")
        result[role + "_box"] = bounds(boxes)
        result[role + "_cells"] = boxes
    result["extra"] = extras
    return result, max(differences, default=0.0)


def restore(page, record, stats, trace):
    t = trace(page.number)
    table = page.get_text("rawdict", flags=0)["blocks"]
    check(record["page"] == page.number + 1, "leaf")
    entries = []
    for entry in record["entries"]:
        r, d = rectify(page, entry, table, t, stats)
        stats["maximum"] = max(stats["maximum"], d)
        entries.append(r)
    return dict(**{k: v for k, v in record.items() if k != "entries"}, entries=entries)


def validate(stats):
    check(
        stats["date_cells"] > 0
        and stats["heading_cells"] > 0
        and stats["maximum"] <= 0.1
        and not any(stats[k] for k in ("unmatched", "multiple", "outside")),
        "unverified anchors",
    )


def pins(geometry, replay, plan):
    check(sha(old.OUT) == replay and sha(PLAN) == plan, "frozen comparison")
    data = opt.verified(geometry)
    a = read(old.OUT)
    check(
        a["implementation"] == sha(Path(old.__file__))
        and a["original"] == geometry
        and data["decision"] == a["decision"]
        and a["decision"]["choice"] is None,
        "earlier failure",
    )
    return dict(
        geometry=geometry,
        replay=replay,
        plan=plan,
        data=data["bindings"]["data"],
        reader=sha(Path(__file__)),
        frame=sha(Path(baseline.__file__)),
        fitz=fitz.VersionBind,
        trace=sha(PYTHON),
        library=sha(Path(pymupdf.__file__).with_name("_extra.so")),
    )


def density(photos, rect, stats, label):
    x, y, u, v = map(round, rect)
    crop = photos[y:v, x:u]
    stats[label + "_size"] += crop.size
    stats[label + "_dark"] += int((crop < 128).sum())


def compare(snapshot, first, second):
    rects = [e[tag + "_box"] for e in (first, second) for tag in KEYS]
    a, b, c, d = bounds(rects)
    left, top = int(a) - 12, int(b) - 18
    crop = snapshot.crop((left, top, int(c) + 42, int(d) + 20)).convert("RGB")
    page = Image.new("RGB", (crop.width, crop.height * 3 + 4), "white")
    page.paste(crop, (0, 0))
    for i, (e, color) in enumerate(((first, "#c72719"), (second, "#116ca8")), 1):
        view = crop.copy()
        marks = ImageDraw.Draw(view)
        for tag in KEYS:
            x, y, u, v = e[tag + "_box"]
            marks.rectangle((x - left, y - top, u - left, v - top), outline=color, width=1)
        page.paste(view, (0, i * (crop.height + 2)))
    return page


def run(geometry, replay, plan):
    start = opt.begin()
    binding = pins(geometry, replay, plan)
    check(not RECORD.exists() and not FIXED.exists(), "retain reference receipts")
    stats = Counter()
    census = Counter()
    examples = []
    first = []
    ledger = []
    FOLDER.mkdir(exist_ok=False, parents=True)
    with fitz.open(source.BOOK) as doc, trace_document(source.BOOK) as trace:
        for n, record in enumerate(source.inputs(binding["data"], "fit", training=True), 1):
            p = doc[record["page"] - 1]
            new = restore(p, record, stats, trace)
            ledger.append(new)
            bitmap = opt.original(p)
            photo = np.asarray(bitmap)
            for a, b in zip(record["entries"], new["entries"], strict=True):
                if len(first) < 4:
                    examples.append(compare(bitmap, a, b))
                    first.append(a["id"])
                for tag in KEYS:
                    density(photo, a[tag + "_box"], census, "before_" + tag)
                    density(photo, b[tag + "_box"], census, "display_" + tag)
                    oldc = a[tag + "_box"]
                    now = b[tag + "_box"]
                    difference = (now[1] + now[3] - oldc[1] - oldc[3]) * 0.5
                    census[tag + "_centres_differ_over_1px"] += int(abs(difference) > 1)
                    census[tag + "_up_over_10px"] += int(difference < -10)
            if n % 100 == 0:
                print(n, round(perf_counter() - start, 1), stats, flush=True)
    picture = Image.new(
        "RGB", (max(i.width for i in examples), sum(i.height + 6 for i in examples)), "#e2e5ec"
    )
    h = 0
    for item in examples:
        picture.paste(item, (0, h))
        h += 6 + item.height
    picture.save(REVIEW)
    print(stats, census)
    validate(stats)
    check(stats["date_cells"] == 4 * 1385 and len(ledger) == 673, "fixed enrolment")
    pack(FIXED, ledger)
    check(
        code(list(unpack(FIXED))) == code(ledger) and binding == pins(geometry, replay, plan), "replay"
    )
    write(
        RECORD,
        dict(
            bindings=binding,
            anchors=stats,
            ink=census,
            ledger=sha(FIXED),
            pictures=sha(REVIEW),
            prefix=first,
            cost=opt.cost(start),
        ),
    )
    print(sha(RECORD), stats)


def verified(pin):
    check(sha(RECORD) == pin, "provenance")
    r = read(RECORD)
    v = r["bindings"]
    check(
        v == pins(v["geometry"], v["replay"], v["plan"])
        and sha(FIXED) == r["ledger"]
        and sha(REVIEW) == r["pictures"],
        "trace closure",
    )
    validate(Counter(r["anchors"]))
    return r


if __name__ == "__main__":
    run(*sys.argv[1:])
