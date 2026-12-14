"""Serialize pre-decode decisions for original-size captures, before grading."""

from __future__ import annotations
from dataclasses import asdict
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
from radial.stream_ink_crossings import decide
from radial.stream_one_sign import original, project
from radial.stream_folio import Glyph
from research import calibrate_stream_ink_crossings as panel
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

OUT = panel.PUB / "freeze.json"
DATA = panel.HERE / "predictions.jsonl.gz"
SCRIPT = "research/emit_stream_ink_crossings.py"
sign = panel.sign
fired = panel.fired


def images():
    for i, (_, _, b) in enumerate(fired.inputs()):
        yield "layout", i, b
    rows = read(panel.HERE / "new.json")
    with ZipFile(panel.HERE / "inputs.zip") as z:
        assert len(z.namelist()) == len(rows)
        for i, (r, f) in enumerate(zip(rows, z.namelist(), strict=True)):
            assert r["file"] == f
            b = z.read(f)
            assert sign.h(b) == r["png"]
            x = original(b)
            assert list(x.size) == r["size"] and r["plane"] == sign.h(project(x)[0])
            assert Glyph.from_image(x).digest == r["pixels"]
            yield r["kind"], i, b


def setup(pin):
    cfg = panel.restore(pin)
    model, eye, earlier = fired.restore(panel.SCORES)
    assert model["fit"] == panel.FIT and cfg["weights"] == eye.weight_sha
    assert eye.threshold == 0.8
    return cfg["selection"]["limit"], eye, earlier


def check(rows, eye, limit, earlier):
    assert len(rows) == 11614 and len(earlier) == 8230
    assert [sum(r["cohort"] == k for r in rows) for k in ("layout", "independent", "facsimile")] == [
        8230,
        3072,
        312,
    ]
    for i, x in enumerate(rows):
        assert x["id"] == i and x["index"] == (i if i < 8230 else i - 8230)
        assert x["proposed"] == (x["score"] > eye.threshold)
        assert (x["crossings"] is not None) == x["proposed"]
        assert x["kept"] == (x["proposed"] and x["crossings"] <= limit)
        if i < len(earlier):
            p = earlier[i]
            assert p["png"] == x["png"] and p["p"] == x["score"] and p["direct"] == x["proposed"]


def restore(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Supply the frozen predictions")
    s = read(OUT)
    assert sha(SCRIPT) == s["program"]
    limit, eye, earlier = setup(s["calibration"])
    assert s["limit"] == limit and s["weights"] == eye.weight_sha
    rows = list(load_rows(DATA, s["predictions"]))
    check(rows, eye, limit, earlier)
    return s, eye, rows, earlier


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not OUT.exists() and not DATA.exists()
    code = sha(SCRIPT)
    limit, eye, prior = setup(pin)
    rows = []
    for k, i, b in images():
        begin = perf_counter()
        im = original(b)
        choice = decide(eye, limit, im)
        elapsed = perf_counter() - begin
        rows.append(
            dict(
                id=len(rows),
                cohort=k,
                index=i,
                png=sign.h(b),
                size=list(im.size),
                seconds=elapsed,
                **asdict(choice),
            )
        )
    check(rows, eye, limit, prior)
    pred = save_rows(DATA, rows)
    assert rows == list(load_rows(DATA, pred))
    timing = {}
    for name in ("layout", "independent", "facsimile"):
        x = [r["seconds"] for r in rows if r["cohort"] == name]
        timing[name] = dict(
            n=len(x), rate=len(x) / sum(x), p50_p95_p99=np.quantile(x, [0.5, 0.95, 0.99]).tolist()
        )
    assert sha(SCRIPT) == code
    cost = receipt(cg, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            program=code,
            calibration=pin,
            weights=eye.weight_sha,
            limit=limit,
            predictions=pred,
            timing=timing,
            cost=cost,
        ),
    )
    print(sha(OUT), timing, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
