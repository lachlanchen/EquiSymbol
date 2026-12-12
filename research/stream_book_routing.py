"""Full-page routing examples. Never put page images in a public receipt."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from io import BytesIO
import os
import time

import cv2
import fitz
import numpy as np
from PIL import Image

from research.stream_legend import EVIDENCE, BANK, CJK, LATIN, FONTROOT
from research.stream_plate_sources import (
    BOOKS,
    WINDOW,
    NATIVE,
    PUBLIC,
    PRIVATE,
    PAGES,
    source,
    read,
    write,
    sha,
    encode,
    signature,
    hashed,
    reservation,
    acquire,
    draw,
    split,
    existing,
    past,
)
from research.stream_pages import blocks, variants
from research.stream_optical_panel import PANEL, FACES
from research.stream_line_data import L
from research.stream_forms import examples, ZIP, SHA
from research.stream_form_detail import SPLIT

PREVIOUS = "5232911b46dc0a1a391eeef2be99d3bbfe2329f12c6256a1247de83132296632"
OLD_SCORE = "6e386a141eb87195dc227aad2340ae3d16ad5a1dcba64cc185d45b06de71e4d3"
OUT = PUBLIC / "routing"
DIR = PRIVATE / "routing"
SOURCES = OUT / "sources.json"
LIST = DIR / "paths.json"
RANGES = {"fit": 32, "dev": 12, "test": 9999}


def binds():
    if sha(PUBLIC / "result.json") != OLD_SCORE or sha(ZIP) != SHA:
        raise ValueError("Changed primary study or FUNSD")
    files = [
        OUT / "study.md",
        Path("research/stream_book_routing.py"),
        Path("research/stream_plate_sources.py"),
        Path("research/stream_pages.py"),
        Path("research/stream_forms.py"),
        Path("research/stream_optical_panel.py"),
        SPLIT,
        PUBLIC / "result.json",
        PUBLIC / "sources.json",
        EVIDENCE / "pages.json",
        EVIDENCE / "optical-panel.json",
        EVIDENCE / "line-data.json",
        BANK / "alphabet.json",
    ]
    return {str(f): sha(f) for f in files}


def secondary(previous):
    used = {r["id"] for r in previous["test"]}
    for name in BOOKS:
        a, b, _ = WINDOW[name]
        with fitz.open(source(name)) as doc:
            for i in range(a, b + 1):
                uid = f"{name}/{i}"
                if split(i) == "test" and uid not in used:
                    yield name, i, draw(doc, i)


def other_books(part, previous):
    used = {r["id"] for r in previous["control"]}
    for b in NATIVE:
        with fitz.open(source(b)) as doc:
            numbers = [
                i for i in range(15, len(doc) - 11) if split(i) == part and f"{b}/{i}" not in used
            ]
            numbers.sort(key=lambda i: hashed(f"router1/{b}/{i}".encode()))
            for i in numbers[: RANGES[part]]:
                yield b, i, draw(doc, i)


def forms(part):
    fit = read(SPLIT)
    if part != "test":
        included = set(fit["fit" if part == "fit" else "internal"])
    for name, pic, _ in examples("testing" if part == "test" else "training"):
        if part == "test" or hashed(pic) in included:
            yield name, Image.open(BytesIO(pic)).convert("L")


def printed(part):
    fonts = {"zh": [CJK[0][0], CJK[1][0]], "en": [LATIN[0][0], LATIN[4][0]]}
    if part == "test":
        assert sha(PANEL / "test.json") == read(EVIDENCE / "optical-panel.json")["test"]["ledger"]
        roster = read(PANEL / "test.json")
        omitted = {t for r in past("test")["typeset"] for t in r["text"].splitlines()}
    else:
        rng = np.random.default_rng(681201)
        enc = read(BANK / "alphabet.json")["alphabet"]
    for lang, mode, span in [("en", "rows", 48), ("zh", "rows", 17), ("zh", "vertical", 16)]:
        if part == "test":
            printed = [r["label"] for r in roster if r["group"] == "font-" + lang][48:]
            pages = [r["label"].splitlines()[0] for r in roster if r["group"] == "page-" + lang]
            text = printed + pages
            assert len(text) == 48
            if set(text) & omitted:
                raise ValueError("Earlier type fixture reused")
            n = 12
        else:
            n = 96
            f = L / ("english.u16" if lang == "en" else "chinese.u16")
            assert sha(f) == read(EVIDENCE / "line-data.json")["files"][f.name]
            mapping = np.memmap(f, dtype="u2", mode="r")
        for k in range(n):
            if part == "test":
                lines = text[k * 4 : k * 4 + 4]
                face = FACES["test"][int(lang == "zh")]
            else:
                lines = []
                for z in range(4):
                    offset = int(rng.integers(0, len(mapping) - span))
                    end = offset + int(rng.integers(span // 2, span + 1))
                    lines.append("".join(enc[x] for x in mapping[offset:end]).strip() or " ")
                face = fonts[lang][k % 2]
            orig = blocks(lines, FONTROOT / face, mode == "vertical", k)
            options = list(variants(orig, k))
            for effect, img in options[:4] if part == "test" else [options[k % 5]]:
                yield (
                    f"{lang}-{mode}",
                    f"{k}-{effect}",
                    img,
                    sha(FONTROOT / face),
                    hashed("\n".join(lines).encode()),
                )


def prepare():
    if SOURCES.exists():
        raise FileExistsError(SOURCES)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    earlier = reservation(PREVIOUS)["rows"]
    pins = binds()
    rows = {}
    seen = {}
    skipped = []
    registry = {}

    def add(part, r, image, kind, positive):
        rec = {**r, "split": part, "kind": kind, "positive_source": positive}
        key = signature(image)
        assert rec["raster"] == key
        if key in seen:
            skipped.append([part, r["id"], seen[key]])
            return
        seen[key] = [part, r["id"]]
        rec["number"] = len(rows.setdefault(part, []))
        rows[part].append(rec)

    def store(part, book, index, image, kind, is_plate=False, old=False, **extras):
        name = f"{book}/{index}"
        data = encode(image)
        k = hashed(data)
        loc = PAGES / "images" / (k + ".png")
        dest = PRIVATE / "inputs" / (k + ".png")
        shared = loc.is_file()
        if not (shared or dest.is_file()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        rec = dict(
            id=name,
            part=part,
            page=index,
            book=book,
            size=list(image.size),
            raster=signature(image),
            png=k,
            earlier=bool(shared),
            previous=bool(old),
            **extras,
        )
        assert acquire(rec).tobytes() == image.tobytes()
        add(part, rec, image, kind, is_plate)

    for part in ("test", "dev", "fit", "control"):
        for r in earlier[part]:
            add(part, r, acquire(r), "previous", part != "control")
        assert len(rows[part]) == len(earlier[part])
    old = existing("test")
    for b, i, image in secondary(earlier):
        store("new", b, i, image, "plate", True, old=(b, i) in old)
    for j, rec in enumerate(rows["new"]):
        rec["ordinal"] = j
    for part in ("test", "dev", "fit"):
        out = "other" if part == "test" else part
        for b, i, img in other_books(part, earlier):
            store(out, b, i, img, "dictionary", old=(b, i) in old)
        for k, img in forms(part):
            store(out, "funsd", k, img, "form")
        if part == "dev":
            for i, r in enumerate(past("dev")["typeset"]):
                img = Image.open(PAGES / "images" / (r["png"] + ".png")).convert("L")
                store(out, "typeset", i, img, "development-type", old=True)
        else:
            for key, i, img, font, text in printed(part):
                store(out, key, i, img, "printed", font=font, lines=text)
        print(part, len(rows[out]), flush=True)
    for part, seq in rows.items():
        assert len({r["id"] for r in seq}) == len(seq)
        registry[part] = {
            "n": len(seq),
            "kinds": Counter(r["kind"] for r in seq),
            "by_book": Counter(r["book"] for r in seq),
            "prior_ocr": Counter(r["book"] for r in seq if r.get("previous")),
            "ordered_sha256": hashed("".join(r["png"] for r in seq).encode()),
        }
    assert binds() == pins
    write(LIST, rows)
    write(
        SOURCES,
        dict(
            bindings=pins,
            counts=registry,
            skipped=skipped,
            index=sha(LIST),
            pages=sum(len(t) for t in rows.values()),
            invocation=os.getenv("INVOCATION_ID"),
            wall=time.perf_counter() - begin,
        ),
    )
    print("closed", sha(SOURCES), registry["new"], len(skipped))


def roster(part, pin):
    if not pin or sha(SOURCES) != pin:
        raise ValueError("Independent panel receipt missing")
    card = read(SOURCES)
    if sha(LIST) != card["index"] or card["bindings"] != binds():
        raise ValueError("Incomplete panel")
    return read(LIST)[part]


if __name__ == "__main__":
    prepare()
