"""Freeze all five policies from real per-window scores. No use of answer keys."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import cv2
import numpy as np

from radial import continuous_page as live, stream_scroll as window, paired_ink
from research import emit_stream_scroll as original
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows

PUB = original.PUBLIC / "continuous"
PRIVATE = original.HERE / "continuous"
OUT = PRIVATE / "bank"
FREEZE = PUB / "freeze.json"
PLAN = "f8d09da98b05059363d3505a1c9e24a7d06fb97fced79d0cb2fc1dde93f1f99e"
BOOK = Path("docs/bilingual.html")
VERSIONS = ("original", "more", "together")
PINS = {
    str(PUB / "protocol.md"): PLAN,
    str(original.FREEZE): "34f852733b1b44649430dfcc379465fc2859186f1c70b48f915a189efd9d66b5",
    str(
        original.PUBLIC / "result.json"
    ): "5153d62b3126bf85c15614422fc915e5fe376b5745891a970ad02f74a9788ffb",
    str(
        original.PUBLIC / "recount.json"
    ): "dbb40cecb5a6efa9996f7dc69b6ccd19c8ae42bdda87cddb516eab5851b27a18",
    "evidence/stream-v1/page-encoder/glance/parallel/reader/numerical.json": "1601596784b4081a9ae2b05e478e592d2a269ae7db5fbb7b10c87043503ed49e",
    "evidence/stream-v1/page-encoder/intervals/freeze.json": "33d6433d857dcf0e3331d1da4511cb12da00256edb44f026ca7c13dcb0b76622",
    "evidence/stream-v1/page-encoder/intervals/result.json": "ed3e4135aca6078dc1974509d4d583977c88c3ef738d016c162f70a08b9edabb",
    str(BOOK): "c5c5a99e1c86eaa0f56a9965d95b3838f441a75559a4fba5c86db248f78d3548",
}
CODE = (
    "radial/continuous_page.py",
    "radial/paired_ink.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    "radial/stream_scroll.py",
    "radial/stream_edges.py",
    "radial/stream_folio.py",
    "research/emit_stream_scroll.py",
    "research/reserve_stream_scroll.py",
    "research/emit_continuous_page.py",
    "research/emit_stream_glance.py",
    "research/stream_exam_kit.py",
)
FILES = ("rows.gz", "images.zip")


def bind():
    assert __debug__ and all(sha(f) == s for f, s in PINS.items())
    info = original.data.enrolled(original.SOURCE)
    assert original.SOURCE == "54f7ab8cfe38ffbe8fcdeeb3cdecb324c3d3d50f43a938610d6c29aa624076ee"
    return dict(
        inputs=PINS, edition=paired_ink.WEIGHTS, sources=original.SOURCE, code={f: sha(f) for f in CODE}
    ), info


def selected(model, q, page, erased, images, used, stats):
    bands = []

    def record(a, b, z):
        assert z.shape == (b - a, 96) and z.dtype == np.float32
        assert np.array_equal(np.isfinite(z), window.mask(b - a))
        bands.append([a, b, sha256(z.astype("<f4", copy=False).tobytes()).hexdigest()])

    outputs, d = model.predict(q, page, window.WINDOWS, erased=erased, record=record)
    assert tuple((a, b) for a, b, _ in bands) == window.windows(len(q), len(page))
    assert d.candidates == window.legal(len(page))
    stats["eligible"] += d.candidates
    stats["evaluated"] += d.evaluated
    stats["windows"] += d.windows
    stats["calls"] += 1
    assert tuple(sorted(outputs)) == tuple(sorted(window.WINDOWS))
    scores = {k: original.answer(outputs[k], page, images, used) for k in window.WINDOWS}
    stats["answers"] += len(scores)
    return dict(bands=bands, diag=asdict(d), responses=scores)


def rows(models, info, images, used, stats):
    for i, (desc, q, page) in enumerate(original.sources(info)):
        erased = desc["condition"] == "erased"
        arms = {k: selected(v, q, page, erased, images, used, stats) for k, v in models.items()}
        yield dict(**desc, methods=arms)
        stats["requests"] += 1
        if (i + 1) % 500 == 0:
            print("requests", i + 1, flush=True)


def frozen(pin):
    if not pin or not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Supply the independent release digest")
    old = read(FREEZE)
    assert old["files"] == {f: sha(OUT / f) for f in FILES}
    b, info = bind()
    assert old["bindings"] == b and old["stats"]["answers"] == 142800
    return old, info, load_rows(OUT / "rows.gz", old["files"]["rows.gz"])


def main(pin):
    start = perf_counter()
    unit = cpu()
    if pin != PLAN or OUT.exists() or FREEZE.exists():
        raise ValueError("Require unused output directory and plan")
    cv2.setNumThreads(1)
    b, info = bind()
    t = perf_counter()
    models = {k: live.Reader.load(k) for k in VERSIONS}
    duration = perf_counter() - t
    stats = Counter()
    used = set()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PRIVATE) as temp:
        folder = Path(temp) / "bank"
        folder.mkdir()
        with ZipFile(folder / "images.zip", "x", compression=ZIP_DEFLATED) as images:
            save_rows(folder / "rows.gz", rows(models, info, images, used, stats))
        assert stats["answers"] == 142800 and stats["requests"] == 9520
        hashes = {f: sha(folder / f) for f in FILES}
        assert b == bind()[0]
        stats["unique"] = len(used)
        report = dict(stats=stats, bindings=b, files=hashes, cost=receipt(unit, start), restore=duration)
        assert not report["cost"]["swap_bytes"] and report["cost"]["seconds"] < 5400
        folder.rename(OUT)
        write(FREEZE, report)
    print(sha(FREEZE), stats, report["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
