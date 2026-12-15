"""Reproduce real calls and file exports on the earliest example of each type."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections import Counter
import sys
import subprocess
import json

from PIL import Image, ImageOps

from radial import capture_mass as app
from radial.stream_selection_base import lexicon
from radial.stream_exchange import loads
from radial.stream_ink_sheet import unpack
from research import grade_stream_ink_mass as grade
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt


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
        assert row["run_axis"] == wanted.get("axis")
    else:
        assert wanted.get("axis") in (None, -1) and row["run_axis"] in (None, -1)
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
    t = perf_counter()
    cg = cpu()
    out = grade.src.PUBLIC / "interface.json"
    if out.exists() or not __debug__ or pin != app.DECISION or sha(grade.RESULT) != pin:
        raise ValueError("Need the genuine original release")
    record = read(grade.RESULT)
    release = grade.emit.check(record["freeze"])
    assert app.admissible(record) == record["eligible"]
    joint = lexicon()[1]
    seen, counts = {}, Counter()
    for row in load_rows(grade.DATA, record["ledger"]):
        g = row["results"]["mass"]
        seen.setdefault((row["cohort"], g["kind"]), g["id"])
    commands = []
    for group in grade.src.SETS:
        keys = {j: k for (c, k), j in seen.items() if c == group}
        path = group + ".jsonl.gz"
        for (r, b), o in zip(
            grade.src.inputs(group, record["input"]),
            load_rows(grade.emit.DIR / path, release["files"][path]),
            strict=True,
        ):
            i = r["id"]
            assert i == o["id"]
            if i not in keys:
                continue
            with TemporaryDirectory(dir=grade.src.PRIVATE) as name:
                photo = Path(name) / "image.png"
                photo.write_bytes(b)
                dest = Path(name) / "capture"
                args = [
                    sys.executable,
                    "-m",
                    "radial.capture_mass",
                    str(photo),
                    "--eqg",
                    "--research",
                    "--output",
                    str(dest),
                ]
                output = json.loads(subprocess.check_output(args))
                wanted = o["run"] if o["checks"]["mass"] else o["old"]
                info = confirm(b, wanted, dest, joint)
                assert (
                    output["mode"] == info["mode"]
                    and output["cells"] == info["cells"]
                    and output["lossless_partition"] == info["lossless"]
                )
                frame = read(dest / "capture.json")["frame"]
                if info["mode"] == "run":
                    assert frame["run_probability"] > frame["run_threshold"]
                counts[group] += 1
                commands.append(dict(group=group, kind=keys[i], example=info))
        assert counts[group] == len(keys)
    # Do not publish addresses or pictures for the historical collections.
    assert sum(counts.values()) == len(seen)
    digest = sha256(json.dumps(commands, sort_keys=True).encode()).hexdigest()
    write(
        out,
        dict(
            bindings={
                p: sha(p)
                for p in (
                    "radial/capture_mass.py",
                    "research/replay_capture_mass.py",
                    "radial/capture_marks.py",
                    "radial/capture_line.py",
                    "radial/stream_ink_mass.py",
                )
            },
            result=pin,
            outputs=record["freeze"],
            commands=counts,
            outcomes=Counter(r["example"]["mode"] for r in commands),
            ordered_digest=digest,
            cost=receipt(cg, t),
        ),
    )
    print(sha(out), counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
