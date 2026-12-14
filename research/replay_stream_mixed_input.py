"""Measure composition, order, original camera geometry and physical re-entry.

No reading labels are needed. Original pages and example exports stay private.
"""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial import glyph_input as gi
from radial.stream_folio import Folio, Glyph, png
from radial.stream_shaping import Shaper
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import loads
from radial.stream_selection_base import lexicon
from research import emit_stream_open_print as archive, replay_stream_image_input as parent
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

PUB = parent.BASE / "mixed"
HOME = archive.src.HOME / "crop-only/mixed"
RESULT = PUB / "result.json"
PLAN = "c68905f57268af293991fb3c1b90ab80ffb901a56b6b1cb5ab3f40eecfa27b97"
HERE = "research/replay_stream_mixed_input.py"
LEFT = "这段文字中有哪些字形？"
RIGHT = "Which drawings are alike?"
BEFORE = "图形"
AFTER = "End."


def marking():
    v, u = np.mgrid[:19, :23]
    pic = np.stack(
        [
            (u * 53 + 19) % 256,
            (v * 81 + 241) % 256,
            (u * v + 37) % 256,
            ((17 * u + 29 * v) % 256) * (u != 0),
        ],
        axis=-1,
    ).astype("u1")
    image = Image.fromarray(pic)
    sign = Glyph.from_image(image)
    assert 0 < sign.pixels()[0, 0, 0] and not sign.pixels()[0, 0, -1]
    return png(image), sign


def check_files(files, expected, packet, joint):
    assert ("input.eqg" in files) == packet
    if packet:
        answer = joint.read(loads(files["input.eqg"], joint)).cells.strip_labels()
        assert answer == expected
    assert unpack(files["input.html"]) == expected
    frames = sorted(f for f in files if f.startswith("input-") and f.endswith(".png"))
    assert Folio.join([files[f] for f in frames]) == expected
    assert set(files) == set(frames) | {"input.html"} | ({"input.eqg"} if packet else set())
    return {f: dict(bytes=len(b), sha256=gi.digest(b)) for f, b in files.items()}


def landmarks(row):
    prev = row["projection"]["detect"]
    mark = {m["position"]: m for m in prev["marks"] if m["inserted"]}
    origins = prev["origins"]
    return origins, [mark[j]["box"] if i is None else row["bounds"][i] for j, i in enumerate(origins)]


def initial(row, z, joint):
    key = row["projection"]["detect"]["visual"]
    index = row["archive"][key]
    data = z.read(index["stream"])
    assert gi.digest(data) == index["stream"]
    page = joint.read(loads(data, joint)).cells.strip_labels()
    assert page.fingerprint == key and len(page) == index["size"]
    return page


def run_command(root, steps, expected, pin, joint, packet):
    root.mkdir(parents=True)
    target = root / "returned"
    command = [
        "/usr/bin/time",
        "-f",
        "%M",
        "-o",
        str(root / "memory.txt"),
        sys.executable,
        "-m",
        "radial.glyph_input",
        "--release",
        pin,
        *map(str, steps),
        "--output",
        str(target),
    ]
    if packet:
        command.append("--packet")
    t = perf_counter()
    out = subprocess.run(command, stdout=subprocess.PIPE, check=True, timeout=105)
    elapsed = perf_counter() - t
    peak = int((root / "memory.txt").read_text()) * 1024
    result = read(target / "index.json")
    assert json.loads(out.stdout) == {k: result[k] for k in ("cells", "visual", "files")}
    assert result["visual"] == expected.fingerprint and result["cells"] == len(expected)
    assets = {f.name: f.read_bytes() for f in target.iterdir() if f.name != "index.json"}
    assert result["files"] == {k: gi.digest(v) for k, v in assets.items()}
    return dict(
        seconds=elapsed,
        peak_rss=peak,
        index=sha(target / "index.json"),
        cells=len(expected),
        visual=expected.fingerprint,
        files=check_files(assets, expected, packet, joint),
    )


def commands(path, data, known, pin, joint):
    path.mkdir()
    image = path / "source"
    image.write_bytes(data)
    ink, g = marking()
    (path / "drawing.png").write_bytes(ink)
    ref = Shaper()
    cells = Folio(ref(LEFT).cells.cells + known.cells + (g,) + ref(RIGHT).cells.cells)
    expanded = Folio(ref(BEFORE).cells.cells + cells.cells + ref(AFTER).cells.cells)
    parts = ["--text", LEFT, "--image", image, "--glyph", path / "drawing.png", "--text", RIGHT]
    stats = {}
    for arm in ("pictures", "encoded"):
        stats[arm] = run_command(path / arm, parts, cells, pin, joint, arm == "encoded")
    base = path / "encoded/returned"
    assert (path / "pictures/returned/input.html").read_bytes() == (base / "input.html").read_bytes()
    for extension in ("html", "eqg"):
        again = ["--text", BEFORE, "--stream", base / ("input." + extension), "--text", AFTER]
        stats[extension] = run_command(path / extension, again, expanded, pin, joint, False)
    assert (path / "html/returned/input.html").read_bytes() == (
        path / "eqg/returned/input.html"
    ).read_bytes()
    return dict(drawing=g.digest, calls=stats)


def check(index, row, page, reference, joint, eye, left, right):
    stats = {}
    expected = landmarks(row)
    for name, pre, post, parts in (
        ("ordinary", left, right, (LEFT, page, RIGHT)),
        ("reversed", right, left, (RIGHT, page, LEFT)),
    ):
        combined = Folio(pre.cells + reference.cells + post.cells)
        t = perf_counter()
        sample = eye.inspect(*parts)
        compute = perf_counter() - t
        assert sample.visual == combined and all(c == c.anonymous() for c in sample.visual.cells)
        first, mid, last = sample.index
        assert mid["source"] == row["key"] and mid["visual"] == reference.fingerprint
        assert first["stop"] == mid["start"] == len(pre)
        assert mid["stop"] == last["start"] == len(pre) + len(reference)
        assert (
            list(mid["origins"]),
            [list(b) if b is not None else None for b in mid["boxes"]],
        ) == expected
        t = perf_counter()
        files = eye.export(sample, packet=True)
        wall = perf_counter() - t
        stats[name] = dict(
            cells=len(combined),
            visual=combined.fingerprint,
            prepare_seconds=compute,
            export_seconds=wall,
            files=check_files(files, combined, True, joint),
        )
    return dict(
        index=index,
        source=row["key"],
        crop_cells=len(reference),
        inserted=expected[0].count(None),
        rectangles=sum(b is not None for b in expected[1]),
        runs=stats,
    )


def main(pin):
    cg = cpu()
    time0 = perf_counter()
    if not __debug__ or not pin or sha(parent.RESULT) != pin or sha(PUB / "protocol.md") != PLAN:
        raise ValueError("Require the signed camera comparison and original design")
    if RESULT.exists() or HOME.exists():
        raise FileExistsError("Preserve earlier checks")
    data = read(parent.RESULT)
    ledger = list(load_rows(parent.DATA, data["ledger"]))
    assert len(ledger) == 490
    category = {}
    selection = []
    for i, row in enumerate(ledger):
        assert i == row["index"]
        k = row["kind"]
        category[k] = category.get(k, 0) + 1
        if category[k] <= 4:
            selection.append(i)
    assert category == data["categories"] and selection == data["indices"]
    eye = gi.GlyphInput(release=pin)
    assert eye.route == data["choice"]
    _, joint = lexicon()
    baseline = Shaper()
    left, right = baseline(LEFT).cells, baseline(RIGHT).cells
    cohort = []
    cold = {}
    HOME.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME.parent) as scratch, ZipFile(archive.PICTURES) as z:
        folder = Path(scratch) / "calls"
        folder.mkdir()
        for i, (row, b) in enumerate(archive.rows(parent.ORIGINAL)):
            if i not in selection:
                continue
            assert row["key"] == ledger[i]["source"] == gi.digest(b)
            ref = initial(row, z, joint)
            checkpoint = check(i, row, b, ref, joint, eye, left, right)
            cohort.append(checkpoint)
            if i in (selection[0], selection[-1]):
                cold[str(i)] = commands(folder / str(i), b, ref, pin, joint)
            print("checked", i, len(ref), ledger[i]["kind"], flush=True)
        assert [v["index"] for v in cohort] == selection and len(cold) == 2
        assert sha(parent.RESULT) == pin
        usage = receipt(cg, time0)
        assert usage["seconds"] < 1200 and usage["peak_bytes"] <= 4 * 2**30 and usage["swap_bytes"] == 0
        folder.rename(HOME)
    write(
        RESULT,
        dict(
            protocol=PLAN,
            camera=pin,
            method=eye.route,
            bindings={
                p: sha(p)
                for p in (
                    HERE,
                    "radial/glyph_input.py",
                    "radial/stream_ink_sheet.py",
                    "radial/stream_folio.py",
                    "radial/stream_exchange.py",
                    "radial/stream_shaping.py",
                )
            },
            cohort=cohort,
            commands=cold,
            cost=usage,
        ),
    )
    print(sha(RESULT), len(cohort), usage, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
