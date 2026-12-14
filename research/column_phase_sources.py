"""Authenticate physical pages, emit a no-text training bank and hide cell endpoints from inference."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import math
from pathlib import Path
import resource
import time
from zipfile import ZipFile

import cv2
import fitz
import numpy as np
import orjson
from PIL import Image, ImageFont

from research.stream_legend import EVIDENCE, FONTROOT, ROOT, read, sha, write
from research.stream_line_data import split
from research.stream_optical_panel import FACES, PDF, encode
from research.stream_pages import PAGES, PUBLIC as PAGES_JSON, blocks, variants

PUBLIC = EVIDENCE / "column-phase"
LOCAL = ROOT / "column-phase"
ARCHIVE = LOCAL / "001.zip"
PREP = PUBLIC / "sources.json"
DESIGN = PUBLIC / "design.md"
ZIP_SHA = "a5255cc4e30da20951b953a82a4960629f84f9f50bb14d6e53681d3f1e7f873a"
DPIN = "6bc41d96ac90777c2295b59046d5c29f361518995ef5ec1a99d679bcefa602ef"
AYTO = Path.home() / "Downloads" / PDF["ayto"]
FACE = FONTROOT / FACES["test"][1]
HEIGHT = 32


def digest(data):
    return sha256(data).hexdigest()


def check(ok, condition):
    if not ok:
        raise ValueError(condition)


def pack(path, records):
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=path.open("wb"), mtime=0, compresslevel=4
    ) as stream:
        for rec in records:
            stream.write(orjson.dumps(rec, option=orjson.OPT_APPEND_NEWLINE))


def unpack(path):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            yield orjson.loads(line)


def bounds(rectangles):
    a, b, c, d = zip(*rectangles)
    return min(a), min(b), max(c), max(d)


def rounded(rect):
    a, b, c, d = rect
    return [math.floor(a), math.floor(b), math.ceil(c), math.ceil(d)]


def rectangle(entry):
    return [int(entry[k]) for k in ("x1", "y1", "x2", "y2")]


def codh(zipper):
    per_page = defaultdict(lambda: defaultdict(list))
    with zipper.open("001/dataset.csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig")):
            per_page[row["page"]][int(row["line"])].append(row)
    names = {Path(n).name for n in zipper.namelist() if n.startswith("001/page/") and n.endswith(".jpg")}
    check(names == set(per_page), "unpaired old print page")
    for key, lines in sorted(per_page.items()):
        leaf = int(key.split("_")[1])
        part = {7: "dev", 8: "test", 9: "test"}.get(leaf % 10, "fit")
        raw = zipper.read("001/page/" + key)
        image = Image.open(io.BytesIO(raw)).convert("L")
        strips = []
        for _, items in sorted(lines.items()):
            boxes = [rectangle(r) for r in items]
            check(
                all(0 <= l < r <= image.width and 0 <= t < d <= image.height for l, t, r, d in boxes),
                "block size",
            )
            check(all(u[3] <= v[1] for u, v in zip(boxes, boxes[1:])), "crossing blocks")
            check(len(set((l, r) for l, _, r, _ in boxes)) == 1, "bent band")
            strips.append(
                dict(
                    rect=rounded(bounds(boxes)),
                    boxes=boxes,
                    multiple=[len(t["character"]) > 1 for t in items],
                    note=sum(bool(t["remark"]) for t in items),
                )
            )
        yield (
            dict(book="omt", key=key, leaf=leaf, part=part, source=digest(raw), vertical=True),
            image,
            strips,
        )


def ayto_lines(page):
    # Use the original filter without changing any of its selectivity. Recover
    # the complete advances for each line, including internal punctuation.
    from research.check_stream_capture import ground

    eligible = Counter(tuple(box) for _, _, box in ground(page)["lines"])
    scale = 1600 / page.rect.width
    strips = []
    bad = 0
    for block in page.get_text("rawdict", flags=0)["blocks"]:
        for item in block.get("lines", []):
            key = tuple(n * scale for n in item["bbox"])
            if not eligible[key]:
                continue
            spans = item["spans"]
            if any(s["size"] < 7.8 or max(s["color"].to_bytes(3, "big")) > 64 for s in spans):
                continue
            eligible[key] -= 1
            row = [k for s in spans for k in s["chars"]]
            while row and row[0]["c"].isspace():
                row.pop(0)
            while row and row[-1]["c"].isspace():
                row.pop()
            if not row:
                bad += 1
                continue
            boxes = [k["bbox"] for k in row]
            edges = (
                [boxes[0][0]] + [(u[2] + v[0]) / 2 for u, v in zip(boxes, boxes[1:])] + [boxes[-1][2]]
            )
            if any(x >= y for x, y in zip(edges, edges[1:])):
                bad += 1
                continue
            cells = [[l * scale, key[1], r * scale, key[3]] for l, r in zip(edges, edges[1:])]
            strips.append(
                dict(rect=rounded(bounds(cells)), boxes=cells, space=sum(k["c"].isspace() for k in row))
            )
    check(not +eligible, "lost original Ayto line")
    return strips, bad


def ayto(index):
    reserved = {
        (k["page"], role): k
        for role, ledger in index.items()
        for k in ledger["original"]
        if k["book"] == "ayto"
    }
    with fitz.open(AYTO) as doc:
        for i, page in enumerate(doc, 1):
            part = split(i)
            if part != "fit" and (i, part) not in reserved:
                continue
            rows, bad = ayto_lines(page)
            if not rows and part == "fit":
                continue
            if part == "fit":
                m = 1600 / page.rect.width
                pix = page.get_pixmap(matrix=fitz.Matrix(m, m), colorspace=fitz.csGRAY)
                image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
                key = digest(encode(image))
            else:
                key = reserved.pop((i, part))["png"]
                image, c = portrait(key)
                check(c == key, "old Ayto PNG")
            yield (
                dict(
                    book="ayto", key=str(i), leaf=i, source=key, part=part, vertical=False, rejected=bad
                ),
                image,
                rows,
            )
    check(not reserved, "unmatched reserved page")


def portrait(key):
    data = (PAGES / "images" / (key + ".png")).read_bytes()
    return Image.open(io.BytesIO(data)).convert("L"), digest(data)


def transform(box, angle, w, h, ow, oh):
    # PIL positive angles turn the paper anticlockwise. Map ALL four
    # advance corners, retain logical reading order and use enclosing boxes.
    if angle == 0:
        return [x * (oh / h if k % 2 else ow / w) for k, x in enumerate(box)]
    c = math.cos(math.radians(angle))
    s = math.sin(math.radians(angle))
    x, y = zip(
        *[
            (ow / 2 + c * (i - w / 2) + s * (j - h / 2), oh / 2 - s * (i - w / 2) + c * (j - h / 2))
            for i in box[::2]
            for j in box[1::2]
        ]
    )
    return [min(x), min(y), max(x), max(y)]


def chinese(index):
    font = ImageFont.truetype(str(FACE), 30)
    for row in index["test"]["typeset"]:
        kind = row["layout"]
        if kind == "columns-en":
            continue
        check(kind in {"columns-zh", "vertical"} and row["missing"] == 0, "Chinese roster")
        i = row["index"]
        strings = row["text"].split("\n")
        vertical = kind == "vertical"
        page = blocks(strings, FACE, vertical, i)
        eff = row["effect"]
        image = dict(variants(page, i))[eff]
        check(digest(encode(image)) == row["png"], "recomposed Chinese page")
        angle = 0.0
        if eff == "skew":
            angle = (-1 if i % 2 else 1) * (1.55 + 0.32 * (i % 5))
        elif eff == "turned":
            angle = (90, 270, 180)[i % 3]
        rows = []
        for j, string in enumerate(strings):
            if vertical:
                x = page.width - 42 - j * 45
                raw = [[x - 18, 16 + k * 36, x + 18, 52 + k * 36] for k in range(len(string))]
            else:
                x = 18 + j // 2 * ((page.width - 132) // 2 + 96)
                y = 52 + j % 2 * 56
                adv = [x + font.getlength(string[:k]) for k in range(len(string) + 1)]
                raw = [[a, y - 27, b, y + 6] for a, b in zip(adv, adv[1:])]
            boxes = [transform(b, angle, *page.size, *image.size) for b in raw]
            rect = rounded(bounds(boxes))
            rows.append(dict(rect=rect, boxes=boxes))
        yield (
            dict(
                book=kind,
                key=f"{kind}-{i}-{eff}",
                part="test",
                leaf=i,
                effect=eff,
                source=row["png"],
                vertical=vertical ^ (angle in (90, 270)),
                angle=angle,
            ),
            image,
            rows,
        )


def address(page, strip):
    x, y, r, d = strip["rect"]
    w, h = page.size
    check(0 <= x < r <= w and 0 <= y < d <= h, "line outside page")


def fingerprint(image):
    return digest(orjson.dumps(image.size) + image.tobytes())


def read_page(entry, zipper):
    if entry["book"] == "omt":
        data = zipper.read("001/page/" + entry["key"])
        key = digest(data)
        page = Image.open(io.BytesIO(data)).convert("L")
    else:
        page, key = portrait(entry["source"])
    check(key == entry["source"] and fingerprint(page) == entry["pixels"], "image changed")
    return page


class Bank:
    """Grey pixels in reading order at 32 px height. Advances are fractional."""

    def __init__(self):
        self.widths = []
        self.pixels = []
        self.cells = []
        self.labels = []

    def append(self, entry, image, lines):
        a = np.asarray(image)
        vert = bool(entry["vertical"])
        for line in lines:
            x, y, r, d = line["rect"]
            crop = a[y:d, x:r]
            if vert:
                crop = crop.T
            w = max(2, round(HEIGHT * crop.shape[1] / crop.shape[0]))
            im = cv2.resize(crop, (w, HEIGHT), interpolation=cv2.INTER_AREA)
            shift = y if vert else x
            ratio = w / crop.shape[1]
            span = (np.array(line["boxes"])[:, [int(vert), int(vert) + 2]] - shift) * ratio
            check((np.diff(span, axis=1) > 0).all(), "nonpositive advance")
            self.widths.append(w)
            self.pixels.append(im.T.copy())
            self.cells.append(span)
            self.labels.append(vert)

    def dump(self):
        w = np.asarray(self.widths)
        count = np.array(list(map(len, self.cells)))
        data = np.concatenate(self.cells)
        payload = dict(
            widths=w.astype("<i4"),
            pixels=np.concatenate(self.pixels),
            boxes=data.astype("<f4"),
            lengths=count.astype("<i4"),
            vertical=np.asarray(self.labels, dtype=np.uint8),
        )
        slot = LOCAL / "bank.npz"
        np.savez(slot, **payload)
        return dict(
            file=slot.name,
            sha256=sha(slot),
            columns=int(w.sum()),
            widths=[int(w.min()), int(w.max())],
            shortest=float(np.min(data[:, 1] - data[:, 0])),
            longest=float(np.max(data[:, 1] - data[:, 0])),
            most=int(count.max()),
            lines=int(len(count)),
            blocks=int(count.sum()),
            nbytes=slot.stat().st_size,
        )


def authenticated():
    check(sha(ARCHIVE) == ZIP_SHA and sha(DESIGN) == DPIN, "source root")
    check(sha(AYTO) == read(EVIDENCE / "optical-panel.json")["files"]["ayto"], "dictionary PDF")
    pages = read(PAGES_JSON)
    index = {}
    for part in ("dev", "test"):
        p = PAGES / (part + ".json")
        check(sha(p) == pages[part]["index"], "old pages index")
        index[part] = read(p)
    return index


def prepare():
    check(not PREP.exists(), "already released")
    cv2.setNumThreads(1)
    start = time.perf_counter()
    index = authenticated()
    counts = defaultdict(Counter)
    held = []
    private = []
    fit = []
    seen = set()
    duplicates = []
    bank = Bank()
    with ZipFile(ARCHIVE) as archive:
        for make in (lambda: chinese(index), lambda: codh(archive), lambda: ayto(index)):
            for entry, image, strips in make():
                for row in strips:
                    address(image, row)
                entry.update(pixels=fingerprint(image), size=list(image.size))
                record = dict(entry, lines=[v["rect"] for v in strips])
                role = entry["part"]
                group = entry["book"] + "/" + role
                if role == "fit":
                    fit.append(record)
                    bank.append(entry, image, strips)
                else:
                    held.append(record)
                    private.append(dict(pixels=entry["pixels"], rows=strips))
                if entry["pixels"] in seen:
                    duplicates.append(entry)
                seen.add(entry["pixels"])
                counts[group].update(
                    pages=1,
                    lines=len(strips),
                    blocks=sum(len(row["boxes"]) for row in strips),
                    multiple=sum(sum(row.get("multiple", [])) for row in strips),
                    notes=sum(row.get("note", 0) for row in strips),
                    spaces=sum(row.get("space", 0) for row in strips),
                    rejected=entry.get("rejected", 0),
                )
            print(dict(counts), flush=True)
    check(not duplicates, duplicates)
    for name, rows in (("fit", fit), ("sources", held), ("targets", private)):
        pack(LOCAL / (name + ".jsonl.gz"), rows)
    manifest = {k + ".jsonl.gz": sha(LOCAL / (k + ".jsonl.gz")) for k in ("fit", "sources", "targets")}
    with ZipFile(ARCHIVE) as archive:
        info = digest(archive.read("001/dataset.csv"))
    files = [
        DESIGN,
        PAGES_JSON,
        EVIDENCE / "optical-panel.json",
        EVIDENCE / "line-data.json",
        EVIDENCE / "legend.json",
        "research/column_phase_sources.py",
        "research/stream_pages.py",
        "research/check_stream_capture.py",
        "research/stream_line_data.py",
        "research/stream_optical_panel.py",
        "research/stream_legend.py",
    ]
    save = bank.dump()
    receipt = dict(
        projection={str(p): sha(p) for p in files},
        sources=dict(omt=ZIP_SHA, table=info, ayto=sha(AYTO), face=sha(FACE)),
        counts=counts,
        distinct=len(seen),
        duplicates=duplicates,
        bank=save,
        private=manifest,
        wall_s=time.perf_counter() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(PREP, receipt)
    print(save, sha(PREP), flush=True)


if __name__ == "__main__":
    prepare()
