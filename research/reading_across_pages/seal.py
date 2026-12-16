"""Rebuild every returned glyph and source rectangle without loading a language model."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import math
from struct import pack
import sys
from time import perf_counter
from zipfile import ZipFile

from PIL import Image

from equisymbol import visual_cache
from equisymbol.scan_intervals import Windows
from radial.stream_folio import Glyph
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from . import data, paper, emit


def field(r, picture, register, white):
    width = r["title"] + r["body"]
    if r["failure"]:
        assert not width and "boxes" not in r
        return (), (), ()
    assert width > 0 and len(r["boxes"]) == len(r["slots"]) == width
    with Image.open(BytesIO(picture)) as im:
        raw = tuple(Glyph.from_image(im.crop(b)) for b in r["boxes"])
        assert all(0 <= a < c <= im.width and 0 <= b < d <= im.height for a, b, c, d in r["boxes"])
    assert emit.tape_hash(raw) == r["observed"]
    assert all(s is None or 0 <= s < len(register) for s in r["slots"])
    working = tuple(raw[i] if s is None else register[s] for i, s in enumerate(r["slots"]))
    boxes = tuple(r["boxes"])
    if r["title"] and r["body"]:
        t = r["title"]
        working = working[:t] + (white,) + working[t:]
        raw = raw[:t] + (white,) + raw[t:]
        boxes = boxes[:t] + (None,) + boxes[t:]
    assert emit.tape_hash(working) == r["working"]
    return working, raw, boxes


def selected(output, mode, n):
    choice = output["chosen"]
    d = output["decision"]
    if mode == "all":
        assert choice == list(range(n)) and d is None
        return choice
    assert len(choice) == 2 and list(d["indices"]) == choice
    possible = list(combinations(range(n), 2))
    assert [tuple(p[:2]) for p in d["margins"]] == possible
    margin = [p[-1] for p in d["margins"]]
    assert all(math.isfinite(m) and m >= 0 for m in margin)
    assert list(possible[margin.index(0)]) == choice
    if mode == "coverage":
        assert d["probability"] is None
    else:
        assert math.isclose(
            d["probability"], 1 / math.fsum(math.exp(-m) for m in margin), rel_tol=5e-12, abs_tol=1e-14
        )
    return choice


def ink(images, seen, expected, cells):
    if expected not in seen:
        assert sha256(images.read(expected)).hexdigest() == expected
        seen.add(expected)
    h = sha256(pack("<I", len(cells)))
    for g in cells:
        h.update(pack("<I", g.width))
        h.update(pack("<I", g.height))
        h.update(g.rgba)
    if h.hexdigest() != expected:
        raise ValueError("Returned ink is not at the claimed source address")


def check_answer(answer, arm, ask, groups, images, seen):
    choice = selected(answer, arm, len(groups))
    offset = {}
    n = count = 0
    for i in choice:
        width = len(groups[i][0])
        if width:
            if n:
                n += 1
            offset[i] = n
            n += width
            k = min(width, 96)
            count += k * width - k * (k - 1) // 2
    failure = None
    try:
        plan = Windows(ask, n)
    except ValueError:
        failure = "question_outside_capacity" if n else "no_visible_source"
    assert answer["issue"] == failure
    if failure:
        assert all(answer[k] is None for k in ("address", "text", "visual", "original"))
        return
    a = answer["address"]
    i, x, y = a["article"], a["start"], a["stop"]
    assert i in offset and 0 <= x < y <= len(groups[i][0]) and y - x == len(answer["text"]) <= 96
    assert a["windows"] == plan.count and a["candidates"] == count
    assert a["copies"] == sum(lo <= offset[i] + x and offset[i] + y <= hi for lo, hi in plan)
    assert math.isfinite(a["score"]) and 0 < a["probability"] <= 1.0000000001
    assert list(groups[i][2][x:y]) == answer["boxes"]
    ink(images, seen, answer["visual"], groups[i][0][x:y])
    ink(images, seen, answer["original"], groups[i][1][x:y])


def check(view, pin, bound, stock, targets, priority):
    rec = emit.confirmed(view, pin, bound)
    _, output, images = emit.paths(view)
    evidence = load_rows(output, rec["rows"])
    assert rec["summary"] == emit.summary(view, load_rows(output, rec["rows"]))
    seen = set()
    counts = Counter()
    register = visual_cache.references() if view == "print" else ()
    white = stock.cells[stock.space]
    with ZipFile(images) as z, ZipFile(paper.PATH) as source:
        for (row, frame), pred in zip(emit.order(view, targets, priority), evidence, strict=True):
            assert all(row[k] == pred[k] for k in ("id", "source", "order"))
            q, pages = stock.fields(row)
            assert len(q) == pred["question"] and len(pages) == len(pred["pages"])
            if frame:
                raw = paper.pictures(source, frame)
                groups = [
                    field(x, blob, register, white) for x, blob in zip(pred["pages"], raw, strict=True)
                ]
            else:
                groups = []
                for (title, body), meta in zip(pages, pred["pages"], strict=True):
                    assert meta == dict(title=len(title), body=len(body), failure=None)
                    a = [stock.cells[k] for k in title]
                    b = [stock.cells[k] for k in body]
                    cells = a + ([white] if a and b else []) + b
                    groups.append((cells, cells, ()))
            counts["articles"] += len(groups)
            counts["questions"] += 1
            for arm in emit.LAYERS:
                answer = pred["answers"][arm]
                check_answer(answer, arm, len(q), groups, z, seen)
                counts["calls"] += 1
                counts["visible"] += int(answer["issue"] is None)
                counts["glyphs"] += len(answer["text"] or "")
        assert len(z.namelist()) == rec["distinct"] == len(seen) and set(z.namelist()) == seen
    assert counts["calls"] == rec["summary"]["calls"]
    return dict(counts)


def verify(pin):
    if not pin or not __debug__ or sha(emit.OUT) != pin:
        raise ValueError("Scores require all optical and digital outputs")
    z = read(emit.OUT)
    assert z["source"] == sha(__file__) and z["complete"]
    spec = emit.inputs(*z["binding"]["pins"])
    assert spec == z["binding"] and set(z["receipts"]) == set(emit.VIEWS)
    for k in emit.VIEWS:
        record = emit.confirmed(k, z["receipts"][k], spec)
        assert record["summary"]["calls"] == z["replay"][k]["calls"]
    return z


def main(digital, printed, *pins):
    start = perf_counter()
    root = data.src.bounds(10, False)
    if emit.OUT.exists():
        raise FileExistsError(emit.OUT)
    original = sha(__file__)
    b = emit.inputs(*pins)
    s = emit.setup(b)
    rel = dict(digital=digital, print=printed)
    counts = {k: check(k, v, b, *s) for k, v in rel.items()}
    assert b == emit.inputs(*pins) and original == sha(__file__)
    cost = data.src.receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        emit.OUT, dict(binding=b, source=original, complete=True, receipts=rel, replay=counts, cost=cost)
    )
    verify(sha(emit.OUT))
    print("terminal", sha(emit.OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
