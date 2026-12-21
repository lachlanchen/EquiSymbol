"""Validate real requests, generated glyph streams, crops and exchange before grading."""

from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile
import sys
import numpy as np
from research.visual_dialogue import common as c, responses
from research.answer_region import emit as previous, study as old
from research.ink_prediction import sources as earlier
from equisymbol.visual_dialogue import answer_region as r
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from . import source, record, study as s, emit


def release(pin):
    closed = s.read("emit", pin)
    manifest = source.roster(closed["source"])
    rows = source.data("validation", manifest)
    if (
        closed["rows"] != len(rows)
        or closed["requests"] != 2 * len(rows)
        or closed["masks"] != len(rows) * 2 * len(s.MODELS)
        or closed["ink"] != s.INK
        or [p["first"] for p in closed["parts"]] != list(range(0, len(rows), emit.PART))
        or closed["identity"]
        != c.digest(c.orjson.dumps(closed["bindings"], option=c.orjson.OPT_SORT_KEYS))
    ):
        raise ValueError("Missing or changed observations")
    for part in closed["parts"]:
        tag = emit.name(part["first"])
        if (
            set(part["files"]) != {tag + v for v in (".bin", ".zip", ".jsonl.gz")}
            or part["address"] != closed["identity"]
            or part["photos"] != min(emit.PART, len(rows) - part["first"])
        ):
            raise ValueError("Incomplete part")
        for k, v in part["files"].items():
            c.check(s.W / k, v)
    return closed, rows


def content(part):
    key = emit.name(part["first"]) + ".jsonl.gz"
    result = list(c.consume(s.W / key, part["files"][key]))
    if len(result) != part["photos"]:
        raise ValueError("Missing rows")
    return result


def returned(z, seen, src, item):
    name = item["glyph_packet"]
    data = z.read(name + ".eqg")
    if c.digest(data) != name:
        raise ValueError("Packet corruption")
    seen.add(name)
    visible = Carrier.receive(lexicon(), data)
    if visible.corrections or len(visible.ink.cells) != 1:
        raise ValueError("Every returned word must fit one glyph")
    glyph = visible.ink.cells[0]
    record = item["maps"]["distribution"]
    if glyph.digest != record["glyph"]:
        raise ValueError("Different crop")
    x, y, u, v = record["box"]
    expected = np.asarray(src.convert("RGBA"))[y:v, x:u]
    if not np.array_equal(expected, glyph.pixels()):
        raise ValueError("Different crop pixels")


def check(req, raw, src, view, pic, device, models, fixed, rows):
    hw = tuple(src["grid"])
    k = src["ordinal"] if view == "intact" else src["donor"]
    if (
        req["question"] != k
        or req["print"] != rows[k]["print"]
        or req["limit"] != emit.LIMIT
    ):
        raise ValueError("Incorrect pairing")
    if req["input"] != previous.camera(record.request(device, pic, rows[k])):
        raise ValueError("Input drift")
    z = np.frombuffer(raw, "<f2").reshape(2, -1, r.HEADS)
    logits, maps, _ = emit.locate(models, fixed, pic, z, hw)
    if req["logits"] != logits or req["maps"] != maps or set(maps) != set(s.MODELS):
        raise ValueError("Changed logits, selections or pixels")


def main(pin):
    start = s.start("seal")
    closed, rows = release(pin)
    train, models = emit.weights(closed["fit"], closed["vizwiz"])
    proc, _ = earlier.processor()
    shell = SimpleNamespace(proc=proc)
    bound = s.bind(
        "seal",
        s.path("emit"),
        s.path("fit"),
        s.R / "record.py",
        s.R / "emit.py",
        old.R / "emit.py",
        c.R / "responses.py",
        earlier.s.R / "sources.py",
        s.M / "print_location.py",
    )
    totals = Counter()
    with ZipFile(source.IMAGES) as photos:
        for part in closed["parts"]:
            root = emit.name(part["first"])
            seen = set()
            with ZipFile(s.W / (root + ".zip")) as z, (s.W / (root + ".bin")).open(
                "rb"
            ) as fd:
                for item in content(part):
                    src = rows[totals["images"]]
                    if (
                        item["ordinal"] != src["ordinal"]
                        or any(item[k] != src[k] for k in ("grid", "size", "rgb", "id"))
                        or set(item["views"]) != set(s.VIEWS)
                    ):
                        raise ValueError("Changed order or axes")
                    pic = source.member(photos, src)
                    hw = src["grid"]
                    for view in s.VIEWS:
                        req = item["views"][view]
                        if fd.tell() != req["offset"]:
                            raise ValueError("Invalid signal address")
                        raw = fd.read(hw[0] * hw[1] * r.HEADS * 4)
                        if c.digest(raw) != req["observation"]:
                            raise ValueError("Signal corruption")
                        check(
                            req,
                            raw,
                            src,
                            view,
                            pic,
                            shell,
                            models,
                            train["constant"],
                            rows,
                        )
                        answer = responses.replay(z, req, seen)
                        returned(z, seen, pic, req)
                        totals.update(
                            requests=1,
                            masks=len(req["maps"]),
                            decisions=len(answer.decisions),
                        )
                    totals["images"] += 1
                if (
                    fd.read(1)
                    or len(seen) != part["packets"]
                    or sorted(z.namelist()) != sorted(k + ".eqg" for k in seen)
                ):
                    raise ValueError("Unclaimed outputs")
            if totals["images"] % (emit.PART * 4) == 0:
                print("verified", totals["images"], flush=True)
    if (
        totals["requests"] != closed["requests"]
        or totals["masks"] != closed["masks"]
        or totals["images"] != len(rows)
    ):
        raise ValueError("Incomplete closure")
    s.release(
        "seal",
        start,
        bound,
        emit=pin,
        source=closed["source"],
        counts=totals,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
