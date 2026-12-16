"""Authenticate images and address transport, then measure the ink under each returned crop."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial.stream_folio import Folio, Glyph
from research.grade_stream_glance import picture
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import emit, sources

OUT = sources.PUBLIC / "coordinates.json"
COORDINATES = sources.PRIVATE / "coordinates.gz"
FILES = ("research/answer_transfer/verify.py", "research/grade_stream_glance.py")


def verified_bytes(z, h):
    data = z.read(h)
    assert sha256(data).hexdigest() == h
    return data


def crop_coverage(size, positions, rects):
    """Compute the union in the original image. Overlapping rectangles never count twice."""
    mask = np.zeros(size[::-1], dtype=bool)
    for x, y, z, t in rects:
        assert 0 <= x < z <= size[0] and 0 <= y < t <= size[1]
        mask[y:t, x:z] = True
    return [i for i, p in enumerate(positions) if p.mask(mask)]


def ink_index(size, positions):
    """Independent recount. Look up scalar occupancy per nonzero pixel, not per rectangle."""
    tag = []
    code = []
    weight = []
    for i, p in enumerate(positions):
        if p.visible:
            y, x = np.nonzero(p.ink)
            key = (p.y + y) * size[0] + p.x + x
            val = p.ink[y, x].astype(np.int64)
        else:
            x, y = p.center
            key = np.array([y * size[0] + x])
            val = np.array([1])
        code.append(key)
        tag.append(np.full(key.size, i, dtype=np.int32))
        weight.append(val)
    order = np.concatenate(code)
    rows, cols = divmod(order, size[0])
    ids = np.concatenate(tag)
    mass = np.concatenate(weight)
    total = np.bincount(ids, weights=mass, minlength=len(positions))
    assert min(total) > 0

    def found(rects):
        # Sweep a one-dimensional x-interval for each affected scan line.
        # This procedure never constructs a union raster.
        match = np.zeros(len(order), dtype=bool)
        for x0, y0, x1, y1 in rects:
            match |= (rows >= y0) & (rows < y1) & (cols >= x0) & (cols < x1)
        return np.flatnonzero(
            2 * np.bincount(ids, weights=mass * match, minlength=len(total)) >= total
        ).tolist()

    return found


def source(press, record, page, pictures, answers, seen):
    assert page["key"] == record["key"] and page["id"] == record["id"]
    typed, questions, image, layout = press.item(record)
    assert [q.fingerprint for q in questions] == page["questions"] and page["typed"] == typed.fingerprint
    assert emit.png(image) == verified_bytes(pictures, page["raster"])
    rgba = image.convert("RGBA")
    seen[0].add(page["raster"])
    im = page["image"]
    rects = im.get("boxes", [])
    assert len(rects) == im["visible"] and bool(im["error"]) == bool(not rects)
    pixels = [Glyph.from_image(rgba.crop(b)) for b in rects]
    recount = ink_index(image.size, layout)

    @lru_cache(maxsize=None)
    def positions(left, right):
        b = rects[left:right]
        visible = crop_coverage(image.size, layout, b)
        assert visible == recount(b)
        return visible

    rows = []
    expected = product(emit.VIEWS, range(2), emit.ASK)
    for r, e in zip(page["records"], expected, strict=True):
        view, slot, mode = e
        assert (r["view"], r["slot"], r["question"]) == e and tuple(r["arms"]) == emit.ARMS
        cells = typed.cells if view == "glyph" else pixels
        for k, out in r["arms"].items():
            failure = (
                "camera" if not cells else "width" if len(cells) + len(questions[slot]) > 960 else None
            )
            assert failure == out.get("error")
            row = dict(view=view, slot=slot, question=mode, model=k, failed=failure)
            if failure is None:
                left, right = out["left"], out["right"]
                assert 0 <= left < right <= len(cells) and right - left <= 96
                strip = Folio(tuple(cells[left:right]))
                assert strip.fingerprint == out["observed"]
                assert strip == picture(verified_bytes(answers, out["rgba"]))
                assert 0 <= out["score"] <= 1.00001 and out["ns"] > 0
                seen[1].add(out["rgba"])
                if view == "glyph":
                    assert out["visible"] == out["observed"]
                    sites = list(range(left, right))
                else:
                    sites = positions(left, right)
                row.update(sites=sites, left=left, right=right, ns=out["ns"])
            rows.append(row)
    return dict(
        key=record["key"],
        id=record["id"],
        printed=len(layout),
        camera_ns=im["ns"],
        visible=[i for i, p in enumerate(layout) if p.visible],
        detected=len(rects),
        unassigned=im.get("unknown", 0),
        tested=len(rows),
        geometric=positions.cache_info().currsize,
        rows=rows,
    )


def signature():
    return {k: sha(k) for k in FILES}


def verified(pin, check):
    if not __debug__ or sha(OUT) != check:
        raise ValueError("Independent coordinate seal needed")
    x = read(OUT)
    assert x["answers"] == pin and x["code"] == signature()
    info, _ = emit.closed(pin)
    assert x["tested"] == info["returns"]
    return info, list(load_rows(COORDINATES, x["ledger"]))


def main(pin):
    start = perf_counter()
    c = cpu()
    if OUT.exists() or COORDINATES.exists():
        raise FileExistsError(OUT)
    spec, raw = emit.closed(pin)
    records = sources.inputs(emit.COHORT)
    press = emit.Press()
    seen = set(), set()
    data = []
    with ZipFile(emit.STORE / "pages.zip") as pictures, ZipFile(emit.STORE / "answers.zip") as answers:
        for i, (x, y) in enumerate(zip(records, raw, strict=True), 1):
            data.append(source(press, x, y, pictures, answers, seen))
            if i % 32 == 0:
                print("images", i, flush=True)
        for z, files in zip((pictures, answers), seen, strict=True):
            assert set(z.namelist()) == files and len(z.namelist()) == len(files)
    h = save_rows(COORDINATES, data)
    assert list(load_rows(COORDINATES, h)) == data
    tested = sum(d["tested"] for d in data)
    geo = sum(d["geometric"] for d in data)
    assert tested == spec["returns"]
    counts = Counter(r["failed"] or "response" for d in data for r in d["rows"])
    assert counts == spec["cases"]
    write(
        OUT,
        dict(
            answers=pin,
            code=signature(),
            ledger=h,
            tested=tested,
            recounted_distinct_regions=geo,
            pages=len(seen[0]),
            unique_answers=len(seen[1]),
            counts=dict(counts),
            cost=receipt(c, start),
        ),
    )
    print(tested, geo, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
