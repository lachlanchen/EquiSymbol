"""Validate the anonymous return channel and grade only complete outputs."""

from __future__ import annotations
import time
import sys
import numpy as np
from radial.stream_folio import png
from research.stream_external_ink import SOURCE, PAIRS
from research.emit_stream_external_ink import (
    FREEZE,
    ARMS,
    LEDGER,
    OUT,
    LOG,
    readback,
    inputs,
    sha,
    read,
    write,
    receipt,
    cpu,
    PIN,
    WEIGHTS,
    Factors,
)
from research.stream_exam_kit import load_rows

RESULT = LOG / "result.json"


def seal(pin):
    if sha(FREEZE) != pin:
        raise ValueError("unknown freeze")
    report = read(FREEZE)
    if (
        report["program"] != sha("research/emit_stream_external_ink.py")
        or report["sources"] != PIN
        or report["fit"] != WEIGHTS
    ):
        raise ValueError("unmatched source or release")
    ref, q = inputs(PIN)
    rows = list(load_rows(LEDGER, report["roster"]))
    if (
        len(q) != len(rows)
        or report["n"] != len(q)
        or [c.digest for c in q.cells] != [r["query"] for r in rows]
    ):
        raise ValueError("wrong query")
    positions = {}
    for a in ARMS:
        info = report["arms"][a]
        cells = readback(a, info["frame"])
        path = OUT / (a + ".bin")
        if sha(path) != info["packet"]:
            raise ValueError("wrong address packet")
        ids = list(Factors(len(ref)).recover(path.read_bytes()).ids)
        if ids != [r["answers"][a]["address"] for r in rows]:
            raise ValueError("address and response disagree")
        for c, m, r in zip(cells.cells, ids, rows, strict=True):
            expected = ref.cells[m - int(a in ("moved", "revalue"))]
            if (
                c.rgba != expected.rgba
                or c.digest != expected.digest
                or c.digest != r["answers"][a]["image"]
            ):
                raise ValueError("unfaithful visual action")
        positions[a] = np.array(ids)
    gaps = np.array([r["answers"]["learned"]["gap"] for r in rows])
    return ref, q, positions, gaps


def compare(y, p, cp, gaps):
    h = {k: v == y for k, v in p.items() if k in ("learned", "raw")}
    correct = h["learned"]
    baseline = h["raw"]
    diff = correct.astype(float) - baseline
    rng = np.random.Generator(np.random.PCG64(20270120))
    n = len(y)
    distribution = np.concatenate([diff[rng.integers(n, size=(250, n))].mean(1) for _ in range(40)])
    interval = np.quantile(distribution, [0.025, 0.975]).tolist()
    moved = p["moved"] == (p["learned"] + 1) % n
    kept = p["revalue"] == p["learned"]
    cases = {
        "first": np.ones(n, bool),
        "win": correct & ~baseline,
        "loss": baseline & ~correct,
        "both_wrong": ~baseline & ~correct,
    }
    passed = bool(correct.mean() >= 0.5 and interval[0] > 0 and moved[gaps > 0].all() and kept.all())

    def counts(mask):
        return dict(n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in h.items()})

    return dict(
        whole=counts(cases["first"]),
        bmp=counts(cp <= 0xFFFF),
        supplementary=counts(cp > 0xFFFF),
        first={k: int(np.argmax(v)) if v.any() else None for k, v in cases.items()},
        counts={k: int(g.sum()) for k, g in cases.items()},
        delta=float(diff.mean()),
        ci=interval,
        shifted=int(moved.sum()),
        respected=int(kept.sum()),
        ties=int((gaps <= 0).sum()),
        passed=passed,
    )


def run(pin):
    tic = time.perf_counter()
    cg = cpu()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    ref, q, p, gaps = seal(pin)
    if sha(PAIRS) != read(SOURCE)["truth"]:
        raise ValueError("key or target changed")
    labels = read(PAIRS)
    y = np.array(labels["targets"])
    cp = np.asarray(labels["keys"])
    if len(set(cp)) != len(q) or sorted(y.tolist()) != list(range(len(q))):
        raise ValueError("invalid pairing")
    results = compare(y, p, cp, gaps)
    examples = {}
    inverse = cp[np.argsort(y)]
    for name, i in results["first"].items():
        if i is None:
            continue
        records = {}
        for k, cell in dict(
            source=q.cells[i],
            gold=ref.cells[y[i]],
            learned=ref.cells[p["learned"][i]],
            raw=ref.cells[p["raw"][i]],
        ).items():
            file = LOG / (name + "-" + k + ".png")
            file.write_bytes(png(cell.original()))
            records[k] = dict(file=file.name, digest=cell.digest, png=sha(file))
        examples[name] = dict(
            ordinal=i,
            code=int(cp[i]),
            learned=int(inverse[p["learned"][i]]),
            raw=int(inverse[p["raw"][i]]),
            pixels=records,
        )
    write(
        RESULT,
        dict(answers=pin, code=sha(__file__), results=results, examples=examples, cost=receipt(cg, tic)),
    )
    print(sha(RESULT), results)


if __name__ == "__main__":
    run(sys.argv[1])
