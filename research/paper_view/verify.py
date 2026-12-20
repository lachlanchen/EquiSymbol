"""Trace each answer back to its camera samples and every original rectangle."""

from __future__ import annotations
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import zip_longest
from math import ceil, floor
from zipfile import ZipFile
import sys
import torch

from equisymbol.visual_dialogue import ink, prompt, reading, paper_view as v
from research.follow_ink import closure, project
from research.visual_dialogue import responses
from research.paired_fields import sources
from . import emit
from .study import (
    D,
    FILES,
    PAGES,
    ARMS,
    QUESTIONS,
    LIMIT,
    R,
    c,
    originals,
    start,
    obtain,
    seal,
)


def records(info):
    if set(info["files"]) != set(FILES):
        raise ValueError("Missing raw trial")
    for k, pin in info["files"].items():
        c.check(D / k, pin)
    return c.consume(D / FILES[0], info["files"][FILES[0]])


def logical(row, name):
    record = row["arms"][name]
    return row["arms"][record["shared"]] if "shared" in record else record


def rects(box, size, positions):
    x, y, r, b = box
    width, height = size
    result = []
    for p in positions:
        a, t, c, d = p.box
        left = x + floor(Fraction(a * (r - x), width))
        top = y + floor(Fraction(t * (b - y), height))
        right = x + ceil(Fraction(c * (r - x), width))
        end = y + ceil(Fraction(d * (b - y), height))
        while top < end:
            bottom = min(end, top + ink.MAX_PIXELS // (right - left))
            result.append([left, top, right, bottom])
            top = bottom
    return result


def restore(proc, raw, photo, i, arm, r, views, names, counts):
    adapt, budget = ARMS[arm]
    region = (
        v.select(photo)
        if adapt
        else v.Field(photo.size, (0, 0, *photo.size), "complete", photo.size, 0, 0)
    )
    if c.orjson.loads(c.orjson.dumps(asdict(region))) != r["field"]:
        raise ValueError("Different global selection")
    if set(r["files"]) != reading.PAGE or c.digest(raw) != r["source"]:
        raise ValueError("Page assets or addresses are wrong")
    data = {}
    for k, pin in r["files"].items():
        name = f"{i}/{arm}/{k}"
        value = views.read(name)
        if c.digest(value) != pin:
            raise ValueError("Changed page packet")
        data[k] = value
        names.add(name)
    linked = reading.restore(data)
    image = linked.picture()
    if ink.visual_hash(image) != r["visual"]:
        raise ValueError("Wrong reassembled paper")
    target = prompt.Plane.prepare(proc, photo.crop(region.box), budget)
    actual = prompt.Plane.prepare(proc, image, prompt.PAGE)
    if (
        actual.grid != target.grid
        or actual.length != r["positions"]
        or not torch.equal(actual.values, target.values)
    ):
        raise ArithmeticError("Input sample drift")
    expected = rects(region.box, image.size, linked.positions)
    if not expected or expected != r["original"]:
        raise ValueError("Native position mismatch")
    lifted = v.Sheet(raw, region, linked, actual.length)
    for glyph, box in zip(lifted.marks(), expected, strict=True):
        if (
            glyph.rgba != photo.crop(box).convert("RGBA").tobytes()
            or glyph.text
            or glyph.suggested
        ):
            raise ValueError("Incomplete original ink")
        counts["rectangles"] += 1
        counts["raw_pixels"] += glyph.width * glyph.height
    counts["views"] += 1
    counts["samples"] += actual.values.numel()
    counts["positions"] += actual.length
    return region.selected


def verify(pin):
    tick = start("freeze")
    torch.set_num_threads(1)
    info = obtain("emit", pin)
    emit.source_only(info["release"])
    proc = project.processor()
    counts = Counter()
    names = set()
    packets = set()
    with ZipFile(D / FILES[1]) as z, ZipFile(D / FILES[2]) as views, (
        D / FILES[3]
    ).open("rb") as maps:
        for i, (r, (scan, raw)) in enumerate(zip_longest(records(info), originals())):
            if (
                r["i"] != i
                or scan != r["scan"]
                or set(r["arms"]) != set(ARMS)
                or sources.physical(raw) != scan["rgb"]
            ):
                raise ValueError("Unexpected scan")
            photo = v.decode(raw)
            changed = v.select(photo).selected
            counts["changed"] += int(changed)
            counts["pages"] += 1
            for arm in emit.cycle(i):
                call = r["arms"][arm]
                if "shared" in call:
                    partner = {"full": "paper", "small": "light"}.get(arm)
                    if (
                        i < 32
                        or changed
                        or call != {"shared": partner}
                        or "shared" in r["arms"][partner]
                    ):
                        raise ValueError("Unexpected repeated call")
                    counts["reused"] += 2
                    continue
                chosen = restore(proc, raw, photo, i, arm, call, views, names, counts)
                if chosen != (changed and ARMS[arm][0]) or set(call["answers"]) != set(
                    QUESTIONS
                ):
                    raise ValueError("Incorrect view or requests")
                if not (
                    0 < call["prepared"] < call["total"]
                    and 0 < call["write_s"] < call["total"]
                ):
                    raise ValueError("Invalid elapsed time")
                for q, text in QUESTIONS.items():
                    result = call["answers"][q]
                    ids = prompt.script(
                        proc.tokenizer, [None, text], [call["positions"]]
                    )
                    if (
                        result["limit"] != LIMIT
                        or result["active"] != len(ids)
                        or result["request"] != c.digest(text)
                    ):
                        raise ValueError("Wrong prompt")
                    answer = responses.replay(z, result, packets)
                    trace = result["trace"]
                    if trace["offset"] != maps.tell() or trace["shape"] != [
                        len(answer.feedback),
                        call["positions"],
                    ]:
                        raise ValueError("Incorrect map addresses")
                    closure.attention(maps, trace)
                    counts["requests"] += 1
                    counts["decisions"] += len(answer.feedback)
            if i % 20 == 0:
                print(i + 1, counts["requests"], "verified", flush=True)
        if (
            maps.read(1)
            or sorted(views.namelist()) != sorted(names)
            or sorted(z.namelist()) != sorted(p + ".eqg" for p in packets)
        ):
            raise ValueError("Trailing or duplicate assets")
    if (
        counts["pages"] != PAGES
        or counts["requests"] != info["counter"]["actual"]
        or counts["changed"] * 2 != info["counter"]["changed_views"]
        or counts["requests"] + counts["reused"] != PAGES * 8
        or len(packets) != info["packets"]
    ):
        raise ValueError("Wrong totals")
    seal(
        "freeze",
        tick,
        dict(emit=pin, counts=counts, packets=len(packets)),
        [R / "verify.py", R / "emit.py", "research/follow_ink/closure.py"],
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
