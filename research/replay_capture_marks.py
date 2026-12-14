"""Reproduce the first stored examples with the ordinary image CLI and reassemble the pixels."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import json
import subprocess
import sys

from PIL import Image, ImageOps

from radial import capture_marks as app
from radial.stream_exchange import loads
from radial.stream_ink_sheet import unpack
from radial.stream_selection_base import lexicon
from research import emit_stream_axis as emit, grade_stream_axis as score, reserve_stream_axis as source
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write


OUT = source.PUBLIC / "interface.json"


def confirm(query, wanted, dest, joint):
    rec = read(dest / "capture.json")
    row = rec["frame"]
    assert row["source"] == rec["input_sha256"] == sha256(query).hexdigest()
    assert rec["release"] == app.DECISION and rec["explicit_research"]
    assert row["mode"] == wanted["mode"] and row["boxes"] == wanted["boxes"]
    assert row["visual"] == wanted["cells"] and row["stop"] == wanted["length"]
    # The page-only comparator has no run proposal. A declined line has
    # an explicit -1 sentinel from Plan, even when the same page path wins.
    if row["mode"] in ("run", "whole"):
        assert row["run_axis"] == wanted["axis"]
    else:
        assert wanted["axis"] is None and row["run_axis"] == -1
    assert row["turns"] == wanted["rotation"] and row["skew"] == wanted["angle"]
    for f, h in rec["files"].items():
        assert sha(dest / f) == h
    gallery = unpack((dest / "stream.html").read_bytes())
    decoded = joint.read(loads((dest / "stream.eqg").read_bytes(), joint)).cells
    assert decoded.fingerprint == gallery.fingerprint == row["visual"]
    with Image.open(BytesIO(query)) as obj:
        full = ImageOps.exif_transpose(obj).convert("RGBA")
    for i, g in enumerate(gallery.cells):
        with Image.open(dest / f"{i:04}.png") as tile:
            assert tile.size == (g.width, g.height) and tile.convert("RGBA").tobytes() == g.rgba
            if rec["reassembled"]:
                assert full.crop(row["boxes"][i]).tobytes() == g.rgba
    if row["mode"] in ("run", "whole"):
        assert rec["reassembled"]
        with Image.open(dest / "reassembled.png") as back:
            assert full.size == back.size and full.tobytes() == back.convert("RGBA").tobytes()
    else:
        assert not rec["reassembled"] and not (dest / "reassembled.png").exists()
    return dict(
        input=row["source"],
        mode=row["mode"],
        cells=len(decoded),
        visual=row["visual"],
        lossless=rec["reassembled"],
        receipt=sha(dest / "capture.json"),
        html=rec["files"]["stream.html"],
        eqg=rec["files"]["stream.eqg"],
    )


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or OUT.exists() or pin != app.DECISION or sha(score.RESULT) != pin:
        raise ValueError("Require the signed release")
    os.umask(0o077)
    r = read(score.RESULT)
    frozen = emit.check(r["freeze"])
    named = app.admissible(r)
    if not named:
        try:
            app.load()
        except ValueError as e:
            assert "research mode" in str(e)
        else:
            raise AssertionError("Research camera became automatic")
    counts = Counter()
    examples = {}
    grades = load_rows(score.DATA, r["ledger"])
    for tag in emit.SETS:
        stream = source.roster.inputs(emit.earlier.PIN) if tag == "repeat" else source.inputs(r["input"])
        file = tag + ".jsonl.gz"
        outputs = load_rows(emit.DIR / file, frozen["files"][file])
        for i, ((q, img), rec) in enumerate(zip(stream, outputs, strict=True)):
            g = next(grades)
            assert g["cohort"] == tag and rec["source"] == q["source"] == sha256(img).hexdigest()
            gt = g["results"]["checked"]
            wanted = rec["run"] if rec["checks"]["checked"] else rec["old"]
            assert (
                gt["id"] == i
                and gt["pixels"] == rec["source"]
                and gt["split"] == rec["checks"]["checked"]
            )
            group = "axis-" + str(wanted["axis"]) if gt["split"] else wanted["mode"]
            counts[tag + "/" + group] += 1
            keys = [tag + "/" + group]
            if gt["kind"] == "scan" and tag == "repeat":
                keys.append("scan/" + str(gt["scores"]["new"]["complete"]))
            for key in keys:
                if key not in examples and wanted["length"] > 0:
                    examples[key] = (tag, i, img, wanted)
    assert next(grades, None) is None
    joint = lexicon()[1]
    with TemporaryDirectory(dir=source.PRIVATE) as t:
        bank = {}
        for k, (tag, i, b, wanted) in examples.items():
            key = tag + str(i)
            if key in bank:
                bank[key]["cases"].append(k)
                continue
            src = Path(t) / (key + ".png")
            src.write_bytes(b)
            d = Path(t) / key
            t0 = perf_counter()
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "radial.capture_marks",
                    str(src),
                    "--research",
                    "--eqg",
                    "--output",
                    str(d),
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            seconds = perf_counter() - t0
            check = confirm(b, wanted, d, joint)
            assert json.loads(run.stdout)["cells"] == check["cells"]
            bank[key] = dict(cases=[k], seconds=seconds, **check)
            print(key, check["mode"], check["cells"], round(seconds, 4), flush=True)
    assert all(sum(v["cells"] for v in bank.values() if k in v["cases"]) > 0 for k in examples)
    cost = receipt(root, start)
    assert not cost["swap_bytes"]
    write(
        OUT,
        dict(
            decision=pin,
            eligible=named,
            counts=dict(counts),
            checks=bank,
            cost=cost,
            code={
                f: sha(f)
                for f in (
                    "radial/capture_marks.py",
                    "research/replay_capture_marks.py",
                    "tests/test_capture_marks.py",
                )
            },
        ),
    )
    print(sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
