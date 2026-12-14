"""Check source preservation through the clean print view, including unknown images."""

from __future__ import annotations

from collections import Counter
import json
import resource
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from safetensors.torch import load_file
from PIL import Image, ImageDraw

from radial.fill_glyphs import speech
from radial.stream_folio import Folio, Glyph, png
from radial.stream_exchange import dumps, loads
from radial.stream_ink_sheet import unpack
from radial.stream_selection_base import lexicon
from radial import stream_printed_fill as model, stream_page_fill as fill
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

PUB = model.RECORDS / "interface"
RULE = "ee79df6fa3137c978cf4a39523480ea14cc715a79cf81754fd86c392e44f71c5"
RESULT = "87904df9e7125aa780c67b72cfe16d60cd6ed55de8fd062eb21cdf24ef0454ef"
OUT = PUB / "replay.json"
FILES = (
    "research/check_stream_printed_fill.py",
    "radial/stream_printed_fill.py",
    "radial/clarify_glyphs.py",
    "radial/stream_page_fill.py",
    "radial/fill_glyphs.py",
    "radial/stream_folio.py",
    "radial/stream_impressions.py",
)
TEXT = {
    "oracle": "甲□文主要刻在龟甲和兽骨上。",
    "moon": "A solar eclipse occurs when the M□on passes between the Earth and the Sun.",
    "opaque": "X denotes a s□□n. 原来的X不变。",
}


def marks():
    im = Image.new("RGBA", (23, 19), (19, 104, 131, 0))
    brush = ImageDraw.Draw(im)
    brush.line([(3, 3), (10, 16), (17, 3), (4, 10), (19, 10)], fill=(73, 9, 90, 182), width=2)
    brush.ellipse([2, 4, 17, 17], outline=(161, 67, 9, 244), width=1)
    return Glyph.from_image(im)


def sample(key, joint):
    text = TEXT[key]
    g = marks()
    slots = tuple(i for i, c in enumerate(text) if c == "□")
    base = joint.alphabet.spelling.render(text.encode()).strip_labels()
    if key == "opaque":
        ids = [i for i, c in enumerate(text) if c == "X"]
        assert len(ids) == 2 and g not in base.cells
        base = Folio(tuple(g if i in (*ids, slots[0]) else v for i, v in enumerate(base.cells)))
    return base, slots


def command(key, out, photo, target):
    args = [sys.executable, "-m", "radial.clarify_glyphs", "--output", str(target), "--release", RESULT]
    page, positions = out
    if key == "opaque":
        stream = target.parent / "intermediate.png"
        stream.write_bytes(page.framed())
        args += ["--frames", str(stream), "--holes", ",".join(map(str, positions))]
    else:
        args += ["--text", TEXT[key], "--marker", "□"]
    if photo:
        args += ["--pictures-only"]
    t = perf_counter()
    v = subprocess.run(args, check=True, stdout=subprocess.PIPE)
    elapsed = perf_counter() - t
    response = read(target / "result.json")
    assert json.loads(v.stdout) == response and response["comparison"] == RESULT
    assert tuple(response["positions"]) == positions and page.fingerprint == response["original"]
    assert all(sha(target / x) == pin for x, pin in response["files"].items())
    return response, elapsed


def check(key, sample, joint, target):
    page, positions = sample
    output = {}
    example = target / key
    example.mkdir()
    (example / "input.png").write_bytes(page.framed())
    a = {}
    for pictures in (True, False):
        folder = target / (key + "-" + str(pictures))
        reply, t = command(key, sample, pictures, folder)
        u = {"seconds": t, "files": reply["files"], "views": reply["views"]}
        output["pictures_only" if pictures else "with_names"] = u
        for k in ["raw", "printed"]:
            f = folder / k
            v = reply["views"][k]
            raw = (f / "ink.png").read_bytes()
            new = fill.page_of(raw)
            restored = Folio.join([p.read_bytes() for p in sorted(f.glob("answer-*.png"))])
            assert unpack((f / "answer.html").read_bytes()) == restored
            assert len(restored) == len(page) and restored.take(positions) == new
            assert all(
                cell == page.cells[j] for j, cell in enumerate(restored.cells) if j not in positions
            )
            assert v["visual"] == restored.fingerprint and v["marks"] == sha(f / "ink.png")
            wire = f / "answer.eqg"
            if pictures:
                assert not wire.exists() and "reading" not in v
                a[k] = raw
            else:
                assert a[k] == raw and v["reading"]["input_sha256"] == v["marks"]
                packet = wire.read_bytes()
                record = loads(packet, joint)
                assert joint.read(record).cells.strip_labels() == restored
                assert dumps(joint.encode(restored)) == packet
                (example / (k + ".png")).write_bytes(raw)
                (example / (k + "-answer.png")).write_bytes(restored.framed())
    print(key, [(k, v["reading"]["preview"]) for k, v in u["views"].items()], flush=True)
    return output


def swap(page, slots):
    replacement = Glyph.from_image(Image.new("RGBA", (7, 29), (5, 67, 24, 36)))
    assert all(page.cells[i] != replacement for i in slots)
    return Folio(tuple(replacement if i in slots else c for i, c in enumerate(page.cells)))


def timing(samples, cases):
    t = perf_counter()
    main = model.PairedFill.load(RESULT)
    start = perf_counter() - t
    interp = fill.Interpreter.load()
    stamps = []
    full = {}
    counter = Counter()
    for k, (page, positions) in samples.items():
        start_sample = perf_counter()
        answers = main.render(page, positions)
        elapsed = perf_counter() - start_sample
        other = main.render(swap(page, positions), positions)
        assert other == answers
        for v in ["raw", "printed"]:
            raw = getattr(answers, v).marks
            report = cases[k]["with_names"]["views"][v]
            assert fill.page_of(raw) == fill.page_of(getattr(other, v).marks)
            assert (
                json.loads(json.dumps(speech(interp.read(raw), report["reading"]["threshold"])))
                == report["reading"]
            )
            from hashlib import sha256

            assert sha256(raw).hexdigest() == report["marks"]
            counter["identical"] += 1
        stamps.extend(fill.page_of(answers.raw.marks).cells)
        laps = []
        for _ in range(7):
            t = perf_counter()
            run = main.render(page, positions)
            laps.append(perf_counter() - t)
            assert answers == run
        full[k] = dict(first=elapsed, seconds=laps, median=float(np.median(laps)))
    parent = read(model.RECORDS / "result.json")
    frozen = read(model.RECORDS / "freeze.json")
    assert sha(model.RECORDS / "freeze.json") == parent["freeze"]
    fit = read(model.RECORDS / "fit-compact.json")
    f = model.HOME / "compact.safetensors"
    assert (
        sha(f) == fit["weights"]
        and sha(model.RECORDS / "fit-compact.json") == frozen["bindings"]["pins"]["compact"]
    )
    short = model.Sharpen("compact")
    short.load_state_dict(load_file(str(f)), strict=True)
    actors = {
        "dense": main.printer,
        "compact": model.Printer(short.requires_grad_(False).eval(), main.printer.pictures),
    }
    warm = {}
    for n in (1, 16):
        raw = fill.as_sheet(Folio(tuple(stamps[i % len(stamps)] for i in range(n))))
        control = {k: r.apply(raw) for k, r in actors.items()}
        stats = {k: [] for k in actors}
        for j in range(31):
            for k in list(actors)[:: 1 if j % 2 == 0 else -1]:
                t = perf_counter()
                output = actors[k].apply(raw)
                stats[k].append(perf_counter() - t)
                assert output == control[k]
        warm[str(n)] = {
            k: dict(seconds=x, median=float(np.median(x)), range=[min(x), max(x)])
            for k, x in stats.items()
        }
    return dict(load=start, full=full, print_only=warm, matched=counter)


def main(pin):
    start = perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    assert __debug__ and pin == RESULT and sha(PUB / "design.md") == RULE and not OUT.exists()
    checkcode = {p: sha(p) for p in FILES}
    _, joint = lexicon()
    samples = {k: sample(k, joint) for k in TEXT}
    with TemporaryDirectory(dir=PUB) as tmp:
        path = Path(tmp)
        results = {k: check(k, v, joint, path) for k, v in samples.items()}
        times = timing(samples, results)
        mark = marks()
        (path / "opaque" / "unknown.png").write_bytes(png(mark.original()))
        assert checkcode == {p: sha(p) for p in FILES}
        assert not (PUB / "examples").exists()
        (PUB / "examples").mkdir()
        for key in TEXT:
            (path / key).rename(PUB / "examples" / key)
    costs = receipt(cg, start)
    costs.update(
        child_user=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime,
        child_system=resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
    )
    assert costs["seconds"] < 900 and costs["swap_bytes"] == 0
    write(
        OUT,
        dict(
            rule=RULE,
            release=RESULT,
            code=checkcode,
            cases=results,
            marks=mark.digest,
            clock=times,
            cost=costs,
            artifacts={
                str(f.relative_to(PUB)): sha(f) for f in sorted((PUB / "examples").rglob("*.png"))
            },
        ),
    )
    print(sha(OUT), costs, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
