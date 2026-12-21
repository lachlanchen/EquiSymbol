"""Authenticate all source views, greedy choices and reversible returns with no target access."""

from collections import Counter
from zipfile import ZipFile
from io import BytesIO
import math
import sys

from PIL import Image
import numpy as np
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink_slots as layer, ink
from . import produce as run, compose
from .study import receive, admission, publish, R, E, MODES, CONTEXT, c


def zipper(source, outcomes):
    inputs = run.inputs(source)
    records = list(c.consume(run.OUT / run.FILES[0], outcomes["files"][run.FILES[0]]))
    if len(records) != len(inputs):
        raise ValueError("Missing answers")
    for i, (r, v) in enumerate(zip(inputs, records, strict=True)):
        if (
            v["key"] != c.digest(r["key"])
            or v["i"] != i
            or v["source"] != r["source"]
            or v["style"] != r["style"]
            or v["lang"] != r["lang"]
            or set(v["methods"]) != set(MODES)
        ):
            raise ValueError("Cases do not agree")
        yield r, v


def load(z, key, ext, seen):
    name = key + "." + ext
    b = z.read(name)
    if c.digest(b) != key:
        raise ValueError("Changed ink")
    seen.add(name)
    return b


def proposals(meta, im):
    rects = meta["boxes"]
    if not (len(rects) <= layer.LIMIT and list(im.size) == meta["dims"]):
        raise ValueError("Wrong size")
    items = [
        layer.Slot(tuple(r), tuple(line), s)
        for r, line, s in zip(rects, meta["lines"], meta["scores"], strict=True)
    ]
    if items != sorted(items, key=lambda t: (t.line, t.box[0])):
        raise ValueError("Wrong order")
    right = {}
    a = layer.foreground(layer.grey(im))
    bands = {(line.top, line.bottom) for line in layer.lines(a)}
    for t in items:
        x, y, r, b = t.box
        u, v = t.line
        if not (
            math.isfinite(t.score)
            and t.score > 0
            and t.line in bands
            and 0 <= right.get(t.line, 0) <= x < r <= im.width
            and u <= y < b <= v
        ):
            raise ValueError("Invalid proposal")
        if layer.tight(a, x, u, r, v) != t.box:
            raise ValueError("Not a tight crop")
        right[t.line] = r
    return items


def decision(p, n):
    logs = p["logs"]
    if len(logs) != n or any(not math.isfinite(a) for a in logs):
        raise ValueError("Invalid decisions")
    if n:
        j = max(range(n), key=logs.__getitem__)
        if (
            p["pick"] != j
            or p["stop"] != "complete"
            or abs(math.fsum(map(math.exp, logs)) - 1) > 2e-6
        ):
            raise ValueError("Wrong mode")
        return j
    if (
        p["stop"] != "abstain"
        or p["pick"] is not None
        or p["png"] is not None
        or p["ink"] is not None
    ):
        raise ValueError("Missing abstention")
    return None


def verify_turn(t, view, seq, row, raw, items, z, seen, counts):
    names = run.HEADS[view]
    n = len(items)
    if (
        t["question"] != seq
        or t["ask"] != c.digest(row["asks"][seq])
        or set(t["arms"]) != set(names)
        or not ((0 < t["tokens"] <= 3072) if n else t["tokens"] == 0)
    ):
        raise ValueError("Wrong prompt")
    counts["prefixes"] += int(n != 0)
    counts["calls"] += 1
    for a, r in t["arms"].items():
        i = decision(r, n)
        verify_packet(r, i, raw, items, z, seen)
        counts["arms"] += 1


def verify_packet(r, i, raw, items, z, seen):
    packet = Carrier.receive(lexicon(), load(z, r["eqg"], "eqg", seen))
    target = (
        Folio(()) if i is None else Folio((Glyph.from_image(raw.crop(items[i].box)),))
    )
    if packet.ink != target or bool(packet.unidentified) != r["opaque"]:
        raise ValueError("Edited answer")
    if i is not None:
        q = raw.crop(items[i].box)
        with Image.open(BytesIO(load(z, r["png"], "png", seen))) as g:
            if (
                g.convert("RGBA").tobytes() != q.convert("RGBA").tobytes()
                or g.size != q.size
            ):
                raise ValueError("Different pixels")
        if compose.press.signature(255 - np.array(q)) != r["ink"]:
            raise ValueError("Bad tight hash")


def check(row, case, mode, db, z, seen, counts):
    m = case["methods"][mode]
    raw = run.fetch(row, mode, db)
    if m["source"] != row["views"][mode]:
        raise ValueError("Wrong page")
    slots = proposals(m, raw)
    counts["images"] += 1
    if mode == "plain":
        return
    if len(m["candidates"]) != len(slots):
        raise ValueError("Candidate count")
    for i, p in enumerate(m["candidates"]):
        if p["stop"] != "complete":
            raise ValueError("Absent candidate")
        verify_packet(p, i, raw, slots, z, seen)
    frame, where = layer.frame(raw, slots)
    if [list(p) for p in where] != m["centers"]:
        raise ValueError("Centre drift")
    with Image.open(BytesIO(load(z, m["frame"], "png", seen))) as rec:
        if ink.visual_hash(rec) != ink.visual_hash(frame):
            raise ValueError("Different frames")
    if m["pixel_ids"] != dict(frame=ink.visual_hash(frame), raw=ink.visual_hash(raw)):
        raise ValueError("Different input views")
    if set(m["views"]) != set(CONTEXT):
        raise ValueError("Missing view")
    for v in CONTEXT:
        if len(m["views"][v]) != 2:
            raise ValueError("Both questions required")
        for j, turn in enumerate(m["views"][v]):
            verify_turn(turn, v, j, row, raw, slots, z, seen, counts)


def main(external):
    clock = admission("freeze")
    returns = receive("returns", external)
    model = receive("fit", returns["fit"])
    pin = returns["source"]
    if model["detector"] != returns["detector"] or pin != model["source"]:
        raise ValueError("Different reader")
    seen = set()
    counts = Counter()
    path = c.check(run.OUT / run.FILES[1], returns["files"][run.FILES[1]])
    with compose.archive(pin, "two") as old, compose.archive(
        pin, "four.zip"
    ) as more, ZipFile(path) as z:
        db = dict(two=old, four=more)
        for i, (row, case) in enumerate(zipper(pin, returns)):
            for mode in MODES:
                check(row, case, mode, db, z, seen, counts)
            if (i + 1) % 100 == 0:
                print("verified", i + 1, flush=True)
        if (
            not len(z.infolist()) == returns["entries"] == len(seen)
            or set(z.namelist()) != seen
        ):
            raise ValueError("Unused or duplicate image")
    if counts != returns["tally"] or counts["arms"] != 11880:
        raise ValueError("Incomplete")
    publish(
        "freeze",
        dict(
            source=pin,
            returns=external,
            fit=returns["fit"],
            files=returns["files"],
            tally=dict(counts),
            entries=len(seen),
        ),
        clock,
        *run.BIND,
        E / "returns.json",
        R / "close.py",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
