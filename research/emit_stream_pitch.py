"""Authenticate and run both cameras before opening the boxes. Keep all frames local."""

from __future__ import annotations

from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

from radial import stream_mark_pitch as pitch
from radial.stream_ink_crossings import decide
from radial.stream_one_sign import original
from research import reserve_stream_pitch as src, emit_stream_axis as old
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

OUT = src.PUBLIC / "freeze.json"
DIR = src.PRIVATE / "replies"
CODE = ("research/emit_stream_pitch.py", *old.CODE)
common = old.earlier


def restore(pin):
    src.verify(pin)
    past = old.check(src.PAST)
    fit, base, reader, _ = old.restore(src.MODEL)
    assert fit == past["bindings"]
    return dict(inputs=pin, fit=fit, prior=src.PAST, code={p: sha(p) for p in CODE}), base, reader, past


def examine(base, reader, image):
    choice = decide(base.sensor, base.limit, image)
    setting = pitch.Partition(reader, base.limit)
    p = None if choice.kept else setting.propose(image)
    if p and p.count:
        levels = setting.detail(image, p)
        boxes = p.boxes(image.size)
        matched = pitch.regular(image.size, p.axis, boxes)
        votes = {
            tag: pitch.decide_regions(p, image.size, reader.threshold, levels, base.limit, tag)
            for tag in pitch.METHODS
        }
    else:
        levels = ()
        matched = False
        votes = dict.fromkeys(pitch.METHODS, False)
    return dict(
        whole=choice.kept,
        proposal=(p.count if p else 0),
        axis=p.axis if p else None,
        confidence=p.confidence if p else None,
        levels=levels,
        matched=matched,
        checks=votes,
    )


def identity(r):
    # The general camera has no run axis. The run camera records -1 on
    # fallback. Keep both raw values in the ledger. Neither is a direction.
    if r["mode"] != "run":
        assert r.get("axis") in (None, -1)
        r = dict(r, axis=None)
    else:
        assert r["axis"] in (0, 1)
    return {
        k: r.get(k)
        for k in ("mode", "cells", "length", "frames", "boxes", "axis", "rotation", "angle", "error")
    }


def baseline(past, tag):
    if tag == "unassigned":
        return repeat(None)
    name = tag + ".jsonl.gz"
    return iter(load_rows(old.DIR / name, past["files"][name]))


def check_against(info, entry):
    if entry is not None:
        assert (info["whole"], info["confidence"], info["checks"]["checked"]) == (
            entry["whole"],
            entry["confidence"],
            entry["checks"]["checked"],
        )


def rows(cohort, pin, base, head, past, archive):
    seen = baseline(past, cohort)
    engines = {k: pitch.mount(base, head, k) for k in pitch.METHODS}
    for i, (meta, raw) in enumerate(src.inputs(cohort, pin)):
        image = original(raw)
        entry = next(seen)
        assert meta["id"] == i
        if entry is not None:
            assert (entry["id"], entry["source"]) == (i, meta["source"])
        # Alternate the order of actual calls. A complete call includes ordinary fallback.
        ab = (base, engines["pitch"])
        if i % 2:
            ab = ab[::-1]
        pair = tuple(common.observation(c, raw, archive, image) for c in ab)
        before, after = pair[::-1] if i % 2 else pair
        info = examine(base, head, image)
        check_against(info, entry)
        assert (before["mode"] == "whole") == info["whole"]
        assert (after["mode"] == "run") == info["checks"]["pitch"]
        if entry is not None:
            assert identity(before) == identity(entry["old"])
        if info["checks"]["pitch"]:
            run = after
        else:
            assert identity(before) == identity(after)
            run = None
        for k in pitch.METHODS[:-1]:
            if info["checks"][k]:
                if run is None:
                    run = common.observation(engines[k], raw, archive, image)
                expected = engines[k].reader.plan(image)
                assert (
                    run["mode"] == "run"
                    and expected.count == run["length"]
                    and expected.axis == run["axis"]
                )
                assert [list(b) for b in expected.boxes(image.size)] == run["boxes"]
        if entry is not None and info["checks"]["checked"]:
            assert identity(run) == identity(entry["run"])
        if run:
            assert run["length"] == info["proposal"] and run["axis"] == info["axis"]
        if i % 512 == 0:
            print(cohort, i, flush=True)
        yield dict(id=i, source=meta["source"], old=before, run=run, principal=after, **info)
    if cohort != "unassigned":
        assert next(seen, None) is None


def controls(base, head, past):
    records = baseline(past, "stability")
    for i, ((kind, j, raw), r) in enumerate(zip(src.old.controls(), records, strict=True)):
        assert r["id"] == i and (kind, j, src.prev.sign.h(raw)) == (r["origin"], r["index"], r["source"])
        info = examine(base, head, original(raw))
        check_against(info, r)
        yield dict(id=i, source=r["source"], origin=kind, index=j, **info)


def main(pin):
    t = perf_counter()
    cg = cpu()
    if not __debug__ or DIR.exists() or OUT.exists():
        raise FileExistsError("Preserve completed outputs")
    bind, base, head, past = restore(pin)
    with TemporaryDirectory(dir=src.PRIVATE) as tmp:
        d = Path(tmp) / "replies"
        d.mkdir()
        with ZipFile(d / "frames.zip", "x") as z:
            for tag in src.SETS:
                save_rows(d / (tag + ".jsonl.gz"), rows(tag, pin, base, head, past, z))
        save_rows(d / "stability.jsonl.gz", controls(base, head, past))
        assert bind == restore(pin)[0]
        files = {p.name: sha(p) for p in sorted(d.iterdir())}
        cost = receipt(cg, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        d.rename(DIR)
        write(OUT, dict(bindings=bind, files=files, cost=cost))
    print(sha(OUT), cost)


def check(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Expected external joint seal")
    r = read(OUT)
    expected = {"frames.zip", "stability.jsonl.gz", *(s + ".jsonl.gz" for s in src.SETS)}
    if (
        r["bindings"] != restore(r["bindings"]["inputs"])[0]
        or set(r["files"]) != expected
        or any(sha(DIR / f) != v for f, v in r["files"].items())
    ):
        raise ValueError("Different release")
    return r


if __name__ == "__main__":
    main(*sys.argv[1:])
