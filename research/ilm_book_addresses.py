"""Enroll complete printed leaves and addressed questions. Do not run a vision model here."""

from collections import Counter, defaultdict
import re
import sys
import time

import fitz
import orjson
from PIL import Image

from research.column_phase_sources import (
    AYTO,
    LOCAL,
    PREP,
    read,
    write,
    sha,
    check,
    pack,
    unpack,
    digest,
    bounds,
    encode,
    split,
)
from research.stream_legend import ROOT, EVIDENCE
from research.check_ilm_paper import resources

HOME = EVIDENCE / "ilm" / "book" / "address"
CACHE = ROOT / "ilm" / "book" / "address"
PREPARE = HOME / "sources.json"
REQUIRE = HOME / "sources.md"
PDF = "0e7ee8049d59ee33263176f7f8c24bf2e112baa240afda50e0f815ca1c5f4ab9"
PARTS = ("fit", "dev", "test")
CENTURY = re.compile(r"\[(?:[0-9]{2}|[A-Z]{2,3})\]")


def commit(data):
    return digest(orjson.dumps(data, option=orjson.OPT_SORT_KEYS))


def original(page):
    scale = 1600 / page.rect.width
    pixels = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pixels.width, pixels.height), pixels.samples)


def render(page, meta):
    im = original(page)
    check(
        tuple(meta["size"]) == im.size and digest(encode(im)) == meta["source"], "original page changed"
    )
    return im


def ink_chars(blocks):
    units = []
    for k, b in enumerate(blocks):
        for j, line in enumerate(b.get("lines", [])):
            if tuple(line["dir"]) != (1.0, 0.0):
                continue
            for i, s in enumerate(line["spans"]):
                if max(s["color"].to_bytes(3, "big")) > 64:
                    continue
                for t, c in enumerate(s["chars"]):
                    if c["c"].isspace():
                        continue
                    box = c["bbox"]
                    if box[2] <= box[0] or box[3] <= box[1]:
                        continue
                    units.append((box[0], c["origin"][1], s["font"], c["c"], box, (k, j, i, t)))
    return units


def rows(blocks, width):
    """Use a heading's baseline, even if the PDF put the next glyph in a new block."""
    units = ink_chars(blocks)
    lines = defaultdict(list)
    for word in units:
        lines[int(word[1])].append(word)
    for first in units:
        x, baseline, face, _, box, where = first
        if face != "Helvetica-Bold" or not 25 <= box[1] <= 626:
            continue
        col = int(x >= width * 0.5)
        row = sorted(
            (
                u
                for k in range(int(baseline) - 1, int(baseline) + 2)
                for u in lines[k]
                if abs(u[1] - baseline) <= 1.0 and int(u[0] >= width * 0.5) == col
            ),
            key=lambda c: c[0],
        )
        if not row or row[0] != first:
            continue
        i = 0
        while i < len(row) and row[i][5][:3] == where[:3]:
            i += 1
        head = row[:i]
        # Exclude internal whitespace even though we ignored external spaces.
        if head[-1][5][3] - where[3] + 1 != i:
            continue
        spelling = "".join(u[3] for u in head)
        if not re.fullmatch("[a-z]{2,24}", spelling):
            continue
        if i == len(row) or row[i][0] - head[-1][4][2] > 12:
            continue
        mark = CENTURY.match("".join(u[3] for u in row[i : i + 5]))
        if not mark:
            continue
        date = row[i : i + len(mark[0])]
        if any(v[0] - u[4][2] > 1.5 for u, v in zip(date, date[1:])):
            continue
        yield dict(
            head=spelling,
            date=mark[0],
            column=col,
            origin=first[5],
            date_origin=date[0][5],
            heading_cells=[u[4] for u in head],
            date_cells=[u[4] for u in date],
        )


def index(meta, page):
    scale = 1600 / page.rect.width
    targets = []
    for rec in rows(page.get_text("rawdict", flags=0)["blocks"], page.rect.width):
        for stem in ("heading", "date"):
            key = stem + "_cells"
            rec[key] = [[scale * v for v in box] for box in rec[key]]
            rec[stem + "_box"] = bounds(rec[key])
        rec["id"] = commit([meta["pdf_page"], rec["origin"], meta["source"]])
        rec["head_hash"] = digest(rec["head"].encode())
        targets.append(rec)
    targets.sort(key=lambda r: (r["column"], r["heading_box"][1], r["heading_box"][0], r["origin"]))
    return targets


def select(pages):
    counts = Counter(x["head"] for m in pages for x in m["entries"])
    for p in pages:
        raw = p["entries"]
        p["candidates"] = len(raw)
        p["entries"] = [r for r in raw if counts[r["head"]] == 1]
        for i, r in enumerate(p["entries"]):
            r["next"] = (
                p["entries"][(i + 1) % len(p["entries"])]["id"] if len(p["entries"]) >= 2 else None
            )


def bindings(plan):
    check(sha(REQUIRE) == plan and sha(AYTO) == PDF, "book or enrollment")
    check(sha(LOCAL / "sources.jsonl.gz") == read(PREP)["private"]["sources.jsonl.gz"], "page roster")
    return {
        str(f): sha(f)
        for f in (
            REQUIRE,
            PREP,
            "research/ilm_book_addresses.py",
            "research/check_ilm_paper.py",
            "research/column_phase_sources.py",
            "research/stream_line_data.py",
            "tests/test_ilm_book_addresses.py",
        )
    }


def enrolled(root):
    held = {int(t["leaf"]): t for t in unpack(root / "sources.jsonl.gz") if t["book"] == "ayto"}
    with fitz.open(AYTO) as doc:
        for n in range(15, 565):
            part = split(n)
            if part != "fit" and n not in held:
                continue
            page = doc[n - 1]
            image = original(page)
            meta = dict(part=part, source=digest(encode(image)), size=image.size, pdf_page=n)
            if part != "fit":
                known = held.pop(n)
                check(
                    known["source"] == meta["source"] and known["part"] == part, "different old pixels"
                )
            meta["entries"] = index(meta, page)
            yield meta
            if n % 50 == 0:
                print(n, flush=True)
    check(not held, "missing old leaf")


def summary(pages):
    cases = [r for p in pages for r in p["entries"]]
    return dict(
        pages=len(pages),
        eligible_pages=sum(bool(p["entries"]) for p in pages),
        distinct_codes=sum(len({r["date"] for r in p["entries"]}) >= 2 for p in pages),
        questions=len(cases),
        before_unique=sum(p["candidates"] for p in pages),
        paired=sum(r["next"] is not None for r in cases),
        codes=dict(sorted(Counter(r["date"] for r in cases).items())),
    )


def roster(pin, part, *, answers=False):
    if part not in PARTS or part != "fit" and answers:
        raise ValueError("Only training labels are exposed here")
    check(sha(PREPARE) == pin, "wrong preparation")
    info = read(PREPARE)
    path = CACHE / (part + (".references" if answers else ".requests") + ".jsonl.gz")
    check(info["private"][path.name] == sha(path), "changed cases")
    return list(unpack(path))


def examples(pages):
    first = next(p for p in pages if p["entries"])
    last = next(p for p in reversed(pages) if p["entries"])
    with fitz.open(AYTO) as doc:
        for title, p, j in (("first", first, 0), ("last", last, -1)):
            image = render(doc[p["pdf_page"] - 1], p)
            row = p["entries"][j]
            x, y, r, b = bounds([row["heading_box"], row["date_box"]])
            crop = image.crop((int(x) - 8, int(y) - 3, int(r) + 9, int(b) + 4))
            path = CACHE / (title + ".png")
            crop.save(path)
            yield dict(id=row["id"], png=sha(path), path=path.name)


def run(plan):
    start = time.perf_counter()
    pinned = bindings(plan)
    check(not PREPARE.exists(), "roster already exists")
    pages = list(enrolled(LOCAL))
    select(pages)
    words = [v for p in pages for v in p["entries"]]
    check(
        len(words) == len({v["id"] for v in words}) == len({v["head"] for v in words}),
        "duplicated enrollment",
    )
    CACHE.mkdir(exist_ok=True, parents=True)
    detail = {}
    files = {}
    public = []
    for part in PARTS:
        group = [p for p in pages if p["part"] == part]
        detail[part] = summary(group)
        view = [
            dict(p, entries=[{k: r[k] for k in ("id", "head", "next")} for r in p["entries"]])
            for p in group
        ]
        for role, data in (("references", group), ("requests", view)):
            path = CACHE / f"{part}.{role}.jsonl.gz"
            check(not path.exists(), "existing roster")
            pack(path, data)
            files[path.name] = sha(path)
        for p in group:
            public.append(
                dict(
                    part=part,
                    pdf_page=p["pdf_page"],
                    source=p["source"],
                    reference=commit(p),
                    requests=[{k: y[k] for k in ("id", "next", "head_hash")} for y in p["entries"]],
                )
            )
    sample = list(examples([p for p in pages if p["part"] == "fit"]))
    qualified = all(
        detail[s]["questions"] >= (500 if s == "fit" else 50) and detail[s]["eligible_pages"] >= 12
        for s in PARTS
    )
    check(bindings(plan) == pinned, "changed inputs")
    cost = dict(seconds=time.perf_counter() - start, cpu=time.process_time(), **resources())
    check(cost["max"] <= 5 << 30 and not cost["swap.peak"] and cost["seconds"] < 1200, "cost")
    doc = dict(
        binds=pinned,
        fitz=fitz.VersionBind,
        book=PDF,
        counts=detail,
        qualified=qualified,
        checks=sample,
        private=files,
        addresses=public,
        cost=cost,
    )
    write(PREPARE, doc)
    print(sha(PREPARE), qualified, cost)


if __name__ == "__main__":
    run(*sys.argv[1:])
