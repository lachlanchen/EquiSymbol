"""Re-run the public CPU product on the first page from every additional source."""

from __future__ import annotations
from base64 import b64decode, b64encode
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import subprocess
import sys

import cv2
import torch
from radial import read_cut_page as product
from radial.stream_exchange import loads
from radial.stream_ink_sheet import unpack
from radial.stream_intermediate import open_observations
from research import check_stream_page_reading as base
from research import emit_stream_crop_readings as release
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt

HERE = "research/check_stream_cut_install.py"
OUT = release.m.PUBLIC / "installation.json"


def install(dest):
    previous = base.arrange(dest, "print")
    probe = """from pathlib import Path
from radial import read_cut_page as p
import sys
p.restore()
for k,v in sys.modules.items():
    if k=='radial' or k.startswith("radial."):
        print(Path(v.__file__).resolve().relative_to(Path.cwd()))
"""
    sources = subprocess.check_output([sys.executable, "-c", probe], text=True).splitlines()
    package = Path("models/glyph-stream/reading/cuts")
    assets = [package / k for k in product.ASSETS]
    assets.extend(release.m.PUBLIC / k for k in ("cuts-fit.json", "verification.json", "result.json"))
    paths = {*map(Path, sources), *assets}
    for src in paths:
        out = dest / src
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, out)
    files = {Path(k) for k in previous["files"]} | paths
    assert not (dest / ".local").exists() and not (dest / "research").exists()
    assert all(
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", str(k)], stdout=subprocess.DEVNULL
        ).returncode
        == 0
        for k in files
    )
    return dict(
        files={str(k): sha(dest / k) for k in sorted(files)},
        bytes=sum(k.stat().st_size for k in files),
        optical_bytes=sum((package / k).stat().st_size for k in product.ASSETS),
    )


def main(pin):
    begin = perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if OUT.exists():
        raise ValueError("Already checked")
    _, _, _, _, answers = release.verify(pin)
    pool = [v for v in answers["pages"] if v["kind"] == "additional"]
    first = {}
    with gzip.open(release.test.PIXELS.parent / "reference.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            first.setdefault(row["collection"], row["id"])
    selected = [q for q in pool if q["key"] in first.values()]
    assert len(selected) == 24
    with TemporaryDirectory(dir=release.m.STORE) as temp, ZipFile(release.test.PIXELS) as archive:
        folder = Path(temp).resolve()
        package = install(folder)
        start = perf_counter()
        reader = product.restore()
        camera = product.Reader.load()
        load = perf_counter() - start
        tallies = []
        for j, case in enumerate(selected):
            raw = archive.read(case["photo"])
            assert product.h(raw) == case["photo"]
            then = perf_counter()
            scan, msg, values, est = product.capture(camera, reader, raw, 0.0)
            dt = perf_counter() - then
            files, info = product.archive(camera, scan, msg, values, est)
            check = (
                case["proposals"]["cuts"] == est.letters
                and b64encode(est.data).decode("ascii") == case["codes"]["cuts"]
                and info["text"] == case["versions"]["cuts"]
            )
            assert all(product.h(v) == info["files"][k] for k, v in files.items())
            sid = product.h(files["original.eqg"])
            assert sid == case["file"]
            assert unpack(files["original.html"]).fingerprint == scan.folio.fingerprint
            assert torch.equal(
                open_observations(scan.folio, est.alphabet, files["observation.eqr"]), values
            )
            assert len(msg.mapping.positions) + len(msg.mapping.excluded) == len(scan.folio)
            cold = None
            if j in {0, 1, 2, 3}:
                img = folder / "sample.png"
                img.write_bytes(raw)
                dst = folder / ("out" + str(j))
                then = perf_counter()
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "radial.read_cut_page",
                        str(img),
                        "--output",
                        str(dst),
                        "--confidence",
                        "0" if j < 2 else "1",
                    ],
                    cwd=folder,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                )
                fresh = json.loads((dst / "reading.json").read_bytes())
                assert (
                    fresh["hypotheses"] == info["hypotheses"]
                    and fresh["equisymbol"] == info["equisymbol"]
                )
                assert b64decode(fresh["equisymbol"]) == est.data
                assert all(sha(dst / k) == s for k, s in fresh["files"].items())
                if j < 2:
                    assert fresh["files"] == info["files"] and fresh["text"] == info["text"]
                else:
                    folio = camera.joint.read(
                        loads((dst / "reading.eqg").read_bytes(), camera.joint)
                    ).cells
                    ix = set(fresh["image_only"])
                    for i, k in enumerate(fresh["positions"]):
                        if k in ix:
                            assert folio.cells[i].digest == scan.folio.cells[k].digest
                cold = dict(
                    wall=perf_counter() - then,
                    confidence=fresh["confidence"],
                    uncertain=len(fresh["image_only"]),
                    times=fresh["seconds"],
                )
            tallies.append(
                dict(
                    key=case["key"],
                    style=case["style"],
                    file=sid,
                    asset=case["photo"],
                    files=info["files"],
                    original_positions=len(est.letters),
                    replayed=check,
                    seconds=dt,
                    cold=cold,
                )
            )
            print(j, check, len(est.letters), round(dt, 4), flush=True)
    result = dict(
        script=sha(HERE),
        release=pin,
        fit=product.PIN,
        load_seconds=load,
        collections=first,
        package=package,
        pages=tallies,
        exact=sum(t["replayed"] for t in tallies),
        cost=receipt(cg, begin),
    )
    write(OUT, result)
    print(sha(OUT), result["exact"], result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
