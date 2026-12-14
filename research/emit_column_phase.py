"""Emit anonymous page geometry in the shipped browser engine before exposing reference advances."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import io
import resource
import struct
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np
import orjson
from PIL import Image

from radial.build_column_filter import HOME, bundle, camera, compile_filter
from research.column_phase_sources import (
    LOCAL as L,
    PUBLIC as P,
    PREP,
    ARCHIVE,
    ZIP_SHA,
    unpack,
    pack,
    check,
    read_page,
    sha,
    read,
    write,
    digest,
)

RUNNER = Path("research/column_emitter.cjs")
FROZEN = P / "freeze.json"
PRIVATE = L / "predictions.jsonl.gz"
FIT = P / "fit.json"
PACK = L / "columns.f32"
CLOSURE = P / "freeze-plan.md"


def bindings(pin):
    check(sha(FIT) == pin, "different terminal model")
    fit = read(FIT)
    check(
        sha(PACK) == fit["deploy"] and all(sha(f) == v for f, v in fit["bindings"].items()),
        "changed model",
    )
    check(all(sha(f) == v for f, v in read(PREP)["projection"].items()), "changed sources")
    check(
        sha(ARCHIVE) == ZIP_SHA
        and sha(L / "sources.jsonl.gz") == read(PREP)["private"]["sources.jsonl.gz"],
        "pages",
    )
    return {
        str(p): sha(p)
        for p in (
            FIT,
            PREP,
            CLOSURE,
            RUNNER,
            HOME / "camera.js",
            HOME / "columns.js",
            HOME / "frame.js",
            HOME / "column_filter.cpp",
            "radial/build_column_filter.py",
            "radial/build_pocket.py",
            "research/emit_column_phase.py",
            "research/assess_column_phase.py",
            "tests/test_column_browser.py",
            "tests/test_column_assessment.py",
        )
    }


def page_rgba(row, z):
    page = read_page(row, z)
    if row["book"] == "omt":
        im = Image.open(io.BytesIO(z.read("001/page/" + row["key"])))
    else:
        im = page
    check(list(im.size) == row["size"], "stale dimensions")
    return np.array(im.convert("RGBA"))


def paper(script, model):
    return (
        (HOME / "frame.js").read_text()
        + "\n"
        + camera(True)
        + "\n"
        + (HOME / "columns.js").read_text()
        + "\n"
        + bundle(script, model)
        + "\n"
        + RUNNER.read_text()
    )


def verify(record, rows, a):
    h = sha256()
    n = 0
    total = 0
    for info in rows:
        for rect in info["phase"]["boxes"]:
            x, y, r, d = rect
            check(0 <= x < r <= a.shape[1] and 0 <= y < d <= a.shape[0], "outside source")
            h.update(struct.pack("<IIII", *rect))
            crop = a[y:d, x:r]
            total += crop.nbytes
            h.update(crop.tobytes())
            n += 1
    check(record == dict(n=n, bytes=total, sha256=h.hexdigest()), "native pixels disagree")


def send(worker, a, boxes, vertical):
    h, w, _ = a.shape
    raw = a.tobytes()
    worker.stdin.write(struct.pack("<II", w, h))
    worker.stdin.write(raw)
    worker.stdin.flush()
    head = worker.stdout.readline()
    check(head, "missing page reply")
    full = orjson.loads(head)
    check(full["input"] == digest(raw), "input drift")
    verify(full["trace"], full["pred"], a)
    prompt = orjson.dumps(dict(lines=boxes, vertical=vertical))
    worker.stdin.write(struct.pack("<I", len(prompt)) + prompt)
    worker.stdin.flush()
    supplied = orjson.loads(worker.stdout.readline())
    verify(supplied["trace"], supplied["test"], a)
    check(
        len(supplied["test"]) == len(boxes) and len(full["pred"]) == len(full["plan"]["bands"]),
        "lost band",
    )
    return full, supplied


def produce(code, source):
    with tempfile.TemporaryDirectory() as tmp:
        js = Path(tmp) / "engine.cjs"
        js.write_text(code)
        worker = subprocess.Popen(
            ["node", "--max-old-space-size=1024", js], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            for i, (entry, a) in enumerate(source):
                full, supplied = send(worker, a, entry["lines"], entry["vertical"])
                yield dict(
                    book=entry["book"],
                    part=entry["part"],
                    key=entry["key"],
                    source=entry["source"],
                    complete=full,
                    guided=supplied,
                )
                if i == 0 or i % 10 == 9:
                    print(
                        i + 1,
                        entry["part"],
                        entry["book"],
                        len(full["pred"]),
                        len(supplied["test"]),
                        flush=True,
                    )
            worker.stdin.close()
            check(not worker.stdout.read() and worker.wait() == 0, "trailing or failed process")
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


def run(pin):
    start = time.perf_counter()
    check(not (FROZEN.exists() or PRIVATE.exists()), "existing emissions")
    original = bindings(pin)
    wasm = compile_filter()
    code = paper(wasm, PACK.read_bytes())
    with ZipFile(ARCHIVE) as z:
        entries = list(unpack(L / "sources.jsonl.gz"))
        rows = list(produce(code, ((v, page_rgba(v, z)) for v in entries)))
    check(
        len(rows) == len(entries) and sha(FIT) == pin and bindings(pin) == original, "changed bindings"
    )
    pack(PRIVATE, rows)

    def trace(side):
        return {col: sum(r[side]["trace"][col] for r in rows) for col in ("n", "bytes")}

    write(
        FROZEN,
        dict(
            bindings=original,
            wasm=digest(wasm),
            wasm_bytes=len(wasm),
            node=subprocess.check_output(["node", "--version"]).decode().strip(),
            driver=digest(code.encode()),
            pages=len(rows),
            source=read(PREP)["private"]["sources.jsonl.gz"],
            predictions=sha(PRIVATE),
            auto=trace("complete"),
            supplied=trace("guided"),
            wall_s=time.perf_counter() - start,
            controller_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        ),
    )
    print(sha(FROZEN))


if __name__ == "__main__":
    run(sys.argv[1])
