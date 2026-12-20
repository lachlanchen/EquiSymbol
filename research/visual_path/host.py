"""Cost of opening a grayscale page up to the original camera input."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter, perf_counter_ns
import sys

import numpy as np
from PIL import Image

from equisymbol import page_flow as flow
from research.glyph_law.inputs import bounds, receipt
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from research.reading_schedule import trial

PUBLIC = Path("evidence/stream-v1/visual-path")
LOCAL = Path(".local/stream-v1/visual-path")
PLAN = PUBLIC / "measurement.md"
RULE = "253c00f8cbed7efdfbce3c298e7fcd3ccf979fdce9cc33a380ed6a33a76291b2"
SOURCES = "2639a46425570fad6dbdee39d0a651df882d8c2e42cbb2eefd464f19db66bb4b"
OUT = PUBLIC / "host.json"
LEDGER = LOCAL / "host.gz"
FILESET = (
    "research/visual_path/host.py",
    "research/reading_schedule/trial.py",
    "research/reading_time/stages.py",
    "equisymbol/page_flow.py",
    "equisymbol/flow_planes.cpp",
    "equisymbol/alphabet_lines.py",
    "equisymbol/alphabet_lines.cpp",
)


def bindings():
    if not __debug__ or sha(PLAN) != RULE:
        raise ValueError("Require the original measurement")
    receipt = trial.authentic(SOURCES)
    assert receipt["admitted"]
    return dict(
        plan=RULE,
        previous=SOURCES,
        records=receipt["records"],
        files={k: sha(k) for k in FILESET},
    )


def enrolled(b):
    old = list(load_rows(trial.ROWS, b["records"]))
    inputs = list(trial.p.timer.stages.cases())
    assert len(old) == 128 and len(inputs) == 64
    out = []
    for i, ((view, position), source, q) in enumerate(inputs):
        prompt = (q, inputs[(i + 2) % len(inputs)][2])
        rows = old[2 * i : 2 * i + 2]
        for lane, row in enumerate(rows):
            assert (row["session"], row["slot"], row["format"], row["index"]) == (
                i,
                lane,
                view,
                position,
            )
            assert sha256(source).hexdigest() == row["source"]
            assert sha256(prompt[lane].encode()).hexdigest() == row["question"]
        out.append((source, prompt, rows))
    return out


def trace(src, reader=flow):
    start = perf_counter_ns()
    im, plane, route = reader.unpack(src)
    t1 = perf_counter_ns()
    page, adjusted = reader.bands(plane)
    t2 = perf_counter_ns()
    grids = list(reader.grids(page, adjusted))
    end = perf_counter_ns()
    return (im, plane, route, page, adjusted, grids), dict(
        decode=t1 - start, bands=t2 - t1, resample=end - t2, total=end - start
    )


def fingerprint(p):
    im, plane, route, page, adjusted, grids = p
    assert im.size == plane.shape[::-1] and np.array_equal(plane, np.asarray(im))
    assert sum(len(g) for _, g, _ in grids) == len(page.boxes)

    def digest(x):
        return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

    return dict(
        shape=list(plane.shape),
        route=route,
        plane=digest(plane),
        ink=digest(page.ink),
        adjusted=digest(adjusted),
        lines=len(page.boxes),
        geometry=digest(page.boxes),
        grids=[
            dict(
                start=i,
                shape=list(grid.shape),
                bytes=grid.nbytes,
                sha=digest(grid),
                fast=fast,
            )
            for i, grid, fast in grids
        ],
    )


def summary(rows):
    by = {}
    for kind in ("clean", "jpeg"):
        group = [r for r in rows if r["format"] == kind]
        n = len(group)

        def describe(values):
            z = np.asarray(values, dtype="f8")
            return dict(
                mean=float(np.mean(z)),
                median=float(np.median(z)),
                p95=float(np.quantile(z, 0.95)),
                low=float(z.min()),
                high=float(z.max()),
            )

        first = [r for r in group if r["repeat"] == 0]
        shapes = Counter(tuple(g["shape"]) for r in first for g in r["field"]["grids"])

        def describe_bytes(k):
            return describe([r[k] for r in first])

        times = {
            k: np.array([r["ns"][k] for r in group], dtype="f8") * 1e-6
            for k in ("decode", "bands", "resample", "total")
        }
        assert np.allclose(
            times["total"], times["decode"] + times["bands"] + times["resample"]
        )
        by[kind] = dict(
            calls=n,
            inputs=len(first),
            compressed_bytes=describe_bytes("size"),
            raster_bytes=describe_bytes("raster"),
            grid_bytes=describe_bytes("grid"),
            marks=describe_bytes("marks"),
            distinct_shapes=len(shapes),
            batches=sum(shapes.values()),
            top_shapes=sorted(shapes.values(), reverse=True)[:10],
            direct_grid=sum(g["fast"] for r in first for g in r["field"]["grids"]),
            formats=dict(Counter(r["field"]["route"] for r in first)),
            ms={k: describe(v) for k, v in times.items()},
            stage_share={
                k: float(v.sum() / times["total"].sum())
                for k, v in times.items()
                if k != "total"
            },
        )
    return by


def profile(inputs, reader=flow, passes=7):
    fields = []
    for src, _, _ in inputs:
        bundle, _ = trace(src, reader)
        with Image.open(BytesIO(src)) as check:
            assert check.mode == "L" and np.array_equal(np.asarray(check), bundle[1])
        fields.append(fingerprint(bundle))
        del bundle
    for cycle in range(passes):
        ids = range(len(inputs))
        for i in reversed(ids) if cycle % 2 else ids:
            src, _, prior = inputs[i]
            metadata = prior[0]
            x, ns = trace(src, reader)
            field = fingerprint(x)
            assert (
                field == fields[i]
                and x[1].nbytes == metadata["memory"]["original_bytes"]
            )
            yield dict(
                session=i,
                format=metadata["format"],
                source=metadata["source"],
                size=len(src),
                raster=x[1].nbytes,
                grid=sum(g["bytes"] for g in field["grids"]),
                marks=metadata["memory"]["positions"],
                field=field,
                ns=ns,
                repeat=cycle,
            )
            del x


def verify(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Changed host timings")
    info = read(OUT)
    assert info["bindings"] == bindings()
    rows = list(load_rows(LEDGER, info["trace"]))
    assert {(r["session"], r["repeat"]) for r in rows} == {
        (i, j) for i in range(64) for j in range(7)
    }
    assert len(rows) == 448 and info["summary"] == summary(rows)
    return info


def main(pin):
    t = perf_counter()
    owner = bounds(3, False)
    if pin != RULE or OUT.exists() or LEDGER.exists():
        raise ValueError("Preserve original readings")
    b = bindings()
    rows = list(profile(enrolled(b)))
    s = summary(rows)
    assert all(q["inputs"] == 32 and q["calls"] == 224 for q in s.values())
    mark = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, mark)) == rows
    assert b == bindings()
    cost = receipt(owner, t)
    assert cost["seconds"] < 600 and not cost["swap_bytes"]
    write(OUT, dict(bindings=b, summary=s, trace=mark, cost=cost))
    verify(sha(OUT))
    print(
        "terminal",
        sha(OUT),
        {k: round(v["ms"]["total"]["median"], 4) for k, v in s.items()},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
