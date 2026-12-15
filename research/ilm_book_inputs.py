"""Training-only labels and unlabeled assessment streams for the printed relation."""

from __future__ import annotations
from functools import lru_cache
import sys
import time

import fitz
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from radial.ilm import ink
from radial.ilm.language import Input, Pieces
from radial.ilm.tokens import vocabulary
from radial.ilm.paper import scan_image
from radial.ilm.correspondence import ends, groups
from radial.stream_folio import Glyph, Folio
from research.ilm_book_addresses import (
    AYTO,
    CACHE,
    HOME,
    PARTS,
    PREPARE,
    bindings,
    check,
    commit,
    read,
    render,
    resources,
    roster,
    sha,
    write,
)
from research.stream_legend import FONTROOT

PLAN = HOME / "protocol.md"
LEDGER = HOME / "prepared.json"
INNER = CACHE / "measured"
SECOND = FONTROOT / "truetype/dejavu/DejaVuSerif.ttf"


def excluded(page):
    output = set()
    same = []
    for block in page.get_text("dict", flags=0)["blocks"]:
        for row in block.get("lines", []):
            for span in row["spans"]:
                if (
                    span["font"] == "Helvetica-Bold"
                    and max(span["color"].to_bytes(3, "big")) <= 64
                    or span["font"] == "Courier"
                    and span["color"] == 0xFFFFFF
                ):
                    word = span["text"].strip().lower()
                    same.append(word)
                    output.add(word)
    import re

    output.update(re.findall("[a-z]+", " ".join(same)))
    return output


def negative(pages, index, i, reserved):
    """Cycle over pages first. An absent heading can still be present in running prose."""
    item = pages[index]["entries"][i]
    for j in range(1, len(pages)):
        nextpage = pages[(index + j) % len(pages)]
        options = [
            u for u in nextpage["entries"] if u["head"] not in reserved and u["head"] != item["head"]
        ]
        if options:
            return min(options, key=lambda u: abs(len(u["head"]) - len(item["head"])))
    raise ValueError("No true negative")


@lru_cache(128)
def newtype(c):
    font = ImageFont.truetype(str(SECOND), size=27)
    page = Image.new("L", (42, 42), 255)
    ImageDraw.Draw(page).text((21, 21), c, font=font, anchor="mm", fill=0)
    return Glyph.from_image(page)


def request(layer, text, role):
    first = layer.stream(text).visual
    encoded = Pieces.native(vocabulary().encode(text))
    check(
        first == layer.stream(encoded).visual == layer.stream(first).blind().visual, "changed question"
    )
    glyphs = [first] if role == "fit" else [first, Folio(tuple(newtype(c) for c in text))]
    check(all(len(g) == len(text) for g in glyphs), "altered print length")
    return glyphs


def mapping(layout):
    pairs = []
    dims = [sum(len(b[j]) for b in layout.bands) for j in range(2)]
    labels = [np.full(d, -1, np.int32) for d in dims]
    start = [0, 0]
    for left, right in layout.bands:
        for pair in groups(ends(left, right, layout.vertical)):
            for k, (i, j) in enumerate(pair):
                labels[k][start[k] + i : start[k] + j] = len(pairs)
            pairs.append(tuple(j - i for i, j in pair))
        start[0] += len(left)
        start[1] += len(right)
    return labels, pairs


def names(queries):
    return [tuple(g.fingerprint for g in p) for p in queries]


def features(im):
    layout = scan_image(im.convert("RGBA"))
    tray = {}
    stamps = {}
    for side, mode in enumerate(("phase", "rate")):
        n = sum(len(r[side]) for r in layout.bands)
        if n:
            stream, x, row, box = ink.features(layout, mode)
            stamps[mode] = stream.fingerprint
        else:
            x = np.empty((0, ink.SIZE), np.uint8)
            row = np.empty(0, np.int32)
            box = np.empty((0, 4), np.int32)
            stamps[mode] = None
        tray[mode] = x
        tray[mode + "_lines"] = row
        tray[mode + "_boxes"] = box
    (tray["first"], tray["second"]), matches = mapping(layout)
    tray["pairs"] = np.asarray(matches, dtype=np.int32).reshape(-1, 2)
    return tray, stamps


def queries(layer, pages, i, blocked):
    page = pages[i]
    split = page["part"]
    prompts = page["entries"]
    controls = [negative(pages, i, j, blocked) for j in range(len(prompts))]
    cases = prompts + controls
    inputs = [request(layer, u["head"], split) for u in cases]
    series = len(cases)
    q = np.zeros((series, 1 if split == "fit" else 2, ink.MAX_KEY, ink.SIZE), np.uint8)
    ql = np.zeros(series, np.int32)
    for j, p in enumerate(inputs):
        for k, g in enumerate(p):
            q[j, k, : len(g)] = ink.key(g.cells)
        ql[j] = len(p[0])
    roster = [
        dict(id=pos["id"], alternative=neg["id"], donor=pos["next"])
        for pos, neg in zip(prompts, controls, strict=True)
    ]
    return dict(query=q, length=ql), roster, names(inputs)


def supervise(tray, entries):
    """A missed label has no training loss. Its evaluation still counts as an error."""
    reply = np.full((len(entries) * 2, 2), -1, np.int32)
    if len(tray["phase"]):
        spec = ink.spans(tray["phase_boxes"], tray["phase_lines"])
        for i, v in enumerate(entries):
            for j, field in enumerate(("heading_box", "date_box")):
                reply[i, j] = ink.best_span(spec, v[field])
    reply[len(entries) :] = -2
    return reply


def pinned(pin, sources):
    check(sha(PLAN) == pin and sha(PREPARE) == sources, "different documents")
    reservation = read(PREPARE)
    check(
        reservation["qualified"]
        and reservation["binds"] == bindings(reservation["binds"][str(HOME / "sources.md")]),
        "cohort",
    )
    modules = (
        PLAN,
        PREPARE,
        "radial/ilm/ink.py",
        "radial/ilm/language.py",
        "radial/ilm/tokens.py",
        "radial/ilm/paper.py",
        "radial/ilm/correspondence.py",
        "radial/offline/camera.js",
        "radial/offline/frame.js",
        "radial/offline/columns.js",
        "models/glyph-stream/bytes.json",
        "research/ilm_book_inputs.py",
        "tests/test_ilm_book_inputs.py",
    )
    return {str(k): sha(k) for k in modules} | {SECOND.name: sha(SECOND)}


def stage():
    import cv2

    cv2.setNumThreads(1)


def main(pin, sources):
    started = time.perf_counter()
    stage()
    original = pinned(pin, sources)
    check(not LEDGER.exists(), "already prepared")
    INNER.mkdir(exist_ok=False, parents=True)
    layer = Input("trained")
    data = []
    groups = {}
    with fitz.open(AYTO) as book:
        for split in PARTS:
            pages = roster(sources, split, answers=split == "fit")
            found = [0, 0]
            counts = []
            for i, p in enumerate(pages):
                leaf = p["pdf_page"]
                page = book[leaf - 1]
                image = render(page, p)
                blocked = excluded(page)
                requests, spec, fingerprints = queries(layer, pages, i, blocked)
                stuff, visual = features(image)
                if split == "fit":
                    gold = supervise(stuff, p["entries"])
                    stuff["answers"] = gold
                    for k in range(2):
                        found[k] += int((gold[:, k] >= 0).sum())
                path = INNER / f"{leaf}.npz"
                with path.open("xb") as f:
                    np.savez(f, **requests, **stuff)
                row = dict(
                    part=split,
                    page=leaf,
                    source=p["source"],
                    visual=visual,
                    selection=commit(sorted(blocked)),
                    sha256=sha(path),
                    cases=spec,
                    questions=commit(fingerprints),
                    phase=len(stuff["phase"]),
                    rate=len(stuff["rate"]),
                    pairs=len(stuff["pairs"]),
                    unequal=int(np.sum(stuff["pairs"][:, 0] != stuff["pairs"][:, 1])),
                )
                counts.append(row)
                data.append(row)
                if (i + 1) % 20 == 0:
                    print(split, i + 1, round(time.perf_counter() - started, 2), flush=True)
            stats = {k: sum(a[k] for a in counts) for k in ("phase", "rate", "pairs", "unequal")}
            groups[split] = dict(
                stats,
                questions=sum(len(r["cases"]) for r in counts),
                pages=len(counts),
                max_page=max(max(a["phase"], a["rate"]) for a in counts),
                max_queries=max(len(a["cases"]) for a in counts),
                trainable=found if split == "fit" else None,
                no_phase=sum(a["phase"] == 0 for a in counts),
                no_pairs=sum(a["pairs"] == 0 for a in counts),
            )
    check(original == pinned(pin, sources), "inputs changed")
    cost = dict(seconds=time.perf_counter() - started, cpu=time.process_time(), **resources())
    check(cost["max"] <= 5 << 30 and not cost["swap.peak"] and cost["seconds"] < 10800, "cost")
    write(LEDGER, dict(binds=original, pages=data, totals=groups, cost=cost))
    print(sha(LEDGER), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
