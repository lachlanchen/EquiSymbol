"""Recover the complete cohort and its actual visual evidence before grading."""

from __future__ import annotations
from collections import Counter
from io import BytesIO
import math
import sys
from time import perf_counter
from zipfile import ZipFile
from PIL import Image
from radial.stream_folio import Folio, Glyph
from research.visual_evidence import grade as prior
from research.stream_legend import write, sha
from research.stream_exam_kit import load_rows
from . import emit as e, train, source as c


OUT = c.OUT / "seal.json"


def scripts():
    return c.ENGINE(
        c.HERE / "seal.py",
        "research/grade_stream_glance.py",
        "research/visual_evidence/grade.py",
        "research/visual_reading/replay.py",
        "radial/stream_folio.py",
        "equisymbol/visible_reply.py",
    )


def packages(src, key, emissions):
    bound = e.bindings(src, key)
    raw = {}
    for name, pin in zip(e.PANELS, emissions, strict=True):
        row = c.admit(c.OUT / ("emit-" + name + ".json"), pin)
        assert row["name"] == name and row["bindings"] == bound
        answers, archive = e.material(name)
        c.PIN(answers, row["answers"])
        c.PIN(archive, row["archive"])
        raw[name] = row
    assert raw["reader"]["meta"]["extra_control"] == 0
    assert raw["general"]["meta"]["components"]["backbone"] == e.app.COUNT
    return bound, raw


def rows(name, packs):
    return load_rows(e.material(name)[0], packs[name]["answers"])


def verify(pin):
    meta = c.admit(OUT, pin)
    bound, raw = packages(meta["source"], meta["calibration"], meta["pins"])
    assert (
        scripts() == meta["code"]
        and bound == meta["bindings"]
        and meta["packages"] == raw
    )
    return meta


def removed(row):
    return not any(
        k in row
        for k in (
            "scores",
            "decisions",
            "left",
            "boxes",
            "spelling",
            "original",
            "working",
            "record",
            "marks",
            "packet",
        )
    )


def validate(row, photo, rules, decode, arms):
    # Gates cannot create a proposal and failures cannot count as refusals.
    if row["failure"] is not None:
        assert (
            row["failure"] == "width" or row["failure"].startswith("camera/")
        ) and removed(row)
        return
    a, b = row["left"], row["right"]
    boxes = row["boxes"]
    assert 0 <= a < b <= row["detected"] and len(boxes) == b - a <= 96
    assert all(
        0 <= x < r <= photo.width and 0 <= y < w <= photo.height for x, y, r, w in boxes
    )
    ink = Folio(tuple(Glyph.from_image(photo.crop(box)) for box in boxes))
    assert ink == decode(row["original"])
    text = decode(row["working"])
    name = prior.decoder(text.cells)
    assert (
        len(text) == len(ink)
        and name.text == row["spelling"]
        and list(name.holes) == row["holes"]
    )
    scores = row["scores"]
    cuts = {k: rules[k] for k in arms}
    assert (
        0 < scores["confidence"] <= 1.00001
        and e.policy(scores, cuts) == row["decisions"]
    )


def agree(row, replay):
    # No equivalence by text alone. Use both streams, the exact interval and the stop action.
    fields = (
        "failure",
        "detected",
        "left",
        "right",
        "boxes",
        "holes",
        "spelling",
        "original",
        "working",
    )
    identical = all(row.get(k) == replay.get(k) for k in fields)
    selected = ("always", "confidence", "separated", "separated_presence", "odds")
    matched = all(
        row.get("decisions", {}).get(k) == replay.get("decisions", {}).get(k)
        for k in selected
    )
    drift = max(
        (
            abs(v - row["scores"][k])
            for k, v in replay.get("scores", {}).items()
            if k in row.get("scores", {})
        ),
        default=0.0,
    )
    return identical, matched, drift


def check(name, bound, src, books, rules, overlap):
    counts = Counter()
    seen = set()
    elapsed = 0.0
    drift = 0.0
    same = 0
    actions = 0
    total = 0
    assembly = 0
    slots = set()
    ref = None
    page = None
    with ZipFile(e.material(name)[1]) as z:

        def decode(key):
            data = z.read(key)
            assert e.pictures.rawsha(data) == key
            seen.add(key)
            return prior.picture(data)

        targets = e.entries(bound, src, name != "compact")
        for (record, raw, q), r in zip(targets, rows(name, books), strict=True):
            assert all(value == r[k] for k, value in record.items())
            identity = (r["kind"], r["id"], r["view"])
            assert (
                identity not in slots
                and math.isfinite(r["elapsed"])
                and r["elapsed"] > 0
            )
            slots.add(identity)
            elapsed += r["elapsed"]
            counts["total"] += 1
            counts[r["kind"] + "/" + r["language"] + "/" + r["view"]] += 1
            if r["failure"]:
                counts["failures"] += 1
            if name == "general":
                assert r["view"] == "clean" and r["limit"] == e.LIMIT
                if r["failure"]:
                    assert removed(r) and r["failure"].startswith("prompt/")
                else:
                    e.responses.replay(z, r, seen)
                continue
            if r["image"] != ref:
                with Image.open(BytesIO(raw)) as image:
                    page = image.convert("RGBA")
                ref = r["image"]
            keys = (
                train.SCORES
                if name == "compact"
                else ("confidence", "separated", "separated_presence")
            )
            validate(r, page, rules, decode, keys)
            if r["failure"] == "width":
                assert r["detected"] + len(q) > 960
            if name == "compact":
                if r["view"] == "clean" and r["id"] in overlap:
                    assert overlap[r["id"]] is None
                    overlap[r["id"]] = r
            else:
                primary = overlap[r["id"]]
                identical, matched, delta = agree(primary, r)
                total += 1
                same += int(identical)
                actions += int(matched)
                assembly += int(identical and matched)
                drift = max(drift, delta)
            if len(slots) % 2048 == 0:
                print("verified", name, len(slots), flush=True)
        members = z.namelist()
        assert len(members) == len(seen) == books[name]["members"]
        assert set(members) == {
            id_ + ".eqg" if name == "general" else id_ for id_ in seen
        }
    assert counts == books[name]["counts"] and elapsed == books[name]["elapsed"]
    note = dict(n=len(slots), seconds=elapsed, members=len(seen))
    if name == "reader":
        assert total == len(overlap)
        note.update(
            identical_proposals=same,
            identical_actions=actions,
            both=assembly,
            largest_score_difference=drift,
            passed=assembly == total,
        )
    return note


def main(src, key, *pins):
    t = perf_counter()
    root = c.bounds(8, False)
    if OUT.exists():
        raise FileExistsError(OUT)
    code = scripts()
    bound, packs = packages(src, key, pins)
    cohort = c.verify(src)
    rules = train.release(key)["rules"]
    subset = {r["id"]: None for r in e.panel(cohort)}
    checks = {}
    for k in e.PANELS:
        checks[k] = check(k, bound, cohort, packs, rules, subset)
        assert all(v is not None for v in subset.values())
    assert packages(src, key, pins) == (bound, packs) and scripts() == code
    cost = c.receipt(root, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            source=src,
            calibration=key,
            pins=list(pins),
            bindings=bound,
            packages=packs,
            checks=checks,
            code=code,
            cost=cost,
        ),
    )
    print(checks, cost, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
