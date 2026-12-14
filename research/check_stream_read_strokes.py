"""Restore the same recognition states on the first image of each collection."""

from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

from PIL import Image
from radial import read_strokes as reader
from radial.stream_ink_sheet import unpack
from radial.stream_exchange import loads
from radial.stream_folio import png
from research import examine_stream_script_ink as isolated
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

HERE = isolated.HERE
OUT = HERE / "commands.json"
SCRIPT = "research/check_stream_read_strokes.py"


def samples():
    first = {}
    marks = load_rows(isolated.OUTPUT, read(isolated.OUT)["ledger"])
    for row, (name, i, c, gray) in zip(marks, isolated.old.samples(False), strict=True):
        assert (row["source"], row["ordinal"]) == (name, i) and c is None
        if name not in first:
            h, d, _ = isolated.old.source.signature(gray, True)
            assert h.hex() == row["raw"] and d.hex() == row["camera"]
            first[name] = row, png(Image.fromarray(gray))
        if len(first) == 4:
            break
    assert len(first) == 4
    return first


def command(joint, folder, kind, source, encoder):
    t = perf_counter()
    response = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "radial.read_strokes",
                "--" + kind,
                str(source),
                "--encoder",
                encoder,
                "--output",
                str(folder),
            ]
        )
    )
    elapsed = perf_counter() - t
    info = read(folder / "votes.json")
    assert all(sha(folder / k) == h for k, h in info["files"].items())
    restored = joint.read(loads((folder / "glyphs.eqg").read_bytes(), joint)).cells
    displayed = unpack((folder / "glyphs.html").read_bytes())
    assert restored.strip_labels() == displayed.strip_labels()
    assert info["original"] == restored.fingerprint == response["original"]
    assert [v.digest for v in restored.cells] == [k["pixel"] for k in info["glyphs"]]
    assert [v["reading"] for v in info["glyphs"]] == response["readings"]
    assert [v["canonical"] for v in info["glyphs"]] == response["canonical"]
    assert len(restored) == response["glyphs"]
    return info, dict(
        kind=kind,
        arm=encoder,
        source=info["input"]["source"],
        seconds=elapsed,
        output=info["files"]["glyphs.eqg"],
        glyphs=len(restored),
        votes=sha(folder / "votes.json"),
    )


def main():
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or sha(isolated.OUT) != reader.ISOLATED:
        raise ValueError("Unexpected state")
    sign = read(isolated.OUT)
    _, joint = reader.lexicon()
    runs = []
    drift = 0.0
    with TemporaryDirectory(dir=isolated.LOCAL) as tmp:
        path = Path(tmp)
        for name, (row, image) in samples().items():
            source = path / (str(len(runs)) + ".png")
            source.write_bytes(image)
            hashes = []
            for arm in ("dense", "field"):
                entry, z = command(joint, path / str(len(runs)), "mark", source, arm)
                hashes.append(z["output"])
                (block,) = entry["glyphs"]
                assert reader.single(image).cells[0].digest == block["pixel"]
                candidate = block["candidates"][0]
                idx, p, *style = row["readings"][arm]
                assert candidate["index"] == idx and entry["encoder"] == arm
                delta = max(
                    abs(p - candidate["mass"]),
                    *(abs(a - b) for a, b in zip(block["style"], style, strict=True)),
                )
                drift = max(drift, delta)
                runs.append(dict(z, source_name=name, ordinal=row["ordinal"], delta=delta))
            assert hashes[0] == hashes[1]
            print(name, len(runs), drift, flush=True)
        page = Path("evidence/stream-v1/flow/browser/page.png")
        stage = path / "page"
        info, scan = command(joint, stage, "scan", page, "field")
        assert info["input"]["kind"] == "print" and info["input"]["positions"] == [
            v["source_address"] for v in info["glyphs"]
        ]
        assert len(set(info["input"]["positions"])) == scan["glyphs"] > 10
        runs.append(scan)
        for i, ext in enumerate(("eqg", "html")):
            reopened, record = command(
                joint, path / ("stream-" + str(i)), "stream", stage / ("glyphs." + ext), "field"
            )
            assert record["output"] == scan["output"] and all(
                a["pixel"] == b["pixel"] and a["candidates"] == b["candidates"]
                for a, b in zip(info["glyphs"], reopened["glyphs"], strict=True)
            )
            runs.append(record)
        text, example = command(joint, path / "text", "text", "水 Moon ☃", "dense")
        assert example["glyphs"] == 8
        runs.append(example)
        assert drift < 1e-4
    write(
        OUT,
        dict(
            commands=runs,
            max_delta=drift,
            release=reader.ISOLATED,
            ledger=sign["ledger"],
            code={
                p: sha(p)
                for p in [
                    SCRIPT,
                    "radial/read_strokes.py",
                    "radial/stream_script_projection.py",
                    "radial/stream_script_ink.py",
                    "radial/quote_page.py",
                ]
            },
            cost=receipt(cg, start),
        ),
    )
    print("verified", sha(OUT), drift, len(runs), scan["glyphs"], flush=True)


if __name__ == "__main__":
    main()
