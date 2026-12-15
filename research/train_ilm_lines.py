"""One fixed convex fit on original SQuAD regions for each channel set."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys
import numpy as np

from radial.ilm.neighbourhood import columns, features, Ranker, METHODS
from radial.ilm.coverage_fit import Loss
from research import prepare_ilm_lines as roster
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows

ROOT = Path("models/glyph-stream/lines")
MODEL = ROOT / "ranker.json"
RESULT = roster.HOME / "fit.json"
FILES = (
    "research/train_ilm_lines.py",
    "radial/ilm/coverage_fit.py",
    "radial/ilm/neighbourhood.py",
    "radial/ilm/overlap.py",
)


def counts(spec):
    meta = spec["counts"]["teach"]
    rows = np.empty((meta["regions"], len(columns("ordered"))), np.float64)
    table = np.empty((2, meta["requests"]), np.int64)
    cursor = 0
    palette = roster.restore(roster.SOURCE / "teach.bin")
    # The press stores equality classes of actual RGBA glyphs. Require a
    # one-to-one assignment and test it against the full ink on fixed rows.
    assert len(palette) == spec["n_fit_shapes"] + 1
    for j, r in enumerate(load_rows(roster.SOURCE / "teach.gz", spec["files"]["teach.gz"])):
        q = r["q"]
        p = r["p"]
        assert min(q + p) > 0 and max(q + p) < len(palette)
        options = [p[a:b] for a, b in r["bounds"]]
        n = len(options)
        table[:, j] = n, r["target"]
        out = features(q, options)
        if j % 509 == 0:
            real = features([palette[i] for i in q], [[palette[i] for i in s] for s in options])
            assert np.array_equal(real, out)
        rows[cursor : cursor + n] = out
        cursor += n
        if j % 10000 == 0:
            print("requests", j, cursor, flush=True)
    assert j + 1 == meta["requests"] and cursor == len(rows)
    return rows, table[0], table[1]


def code():
    return {name: sha(Path(name)) for name in FILES}


def available(pin, fit):
    if not __debug__ or sha(RESULT) != fit:
        raise ValueError("Supply the original training digest")
    outcome = read(RESULT)
    assert outcome["inputs"] == pin and outcome["source"] == code()
    assert sha(MODEL) == outcome["weights"]
    return {name: Ranker.load(MODEL, outcome["weights"], mode=name) for name in METHODS}


def main(pin):
    start = perf_counter()
    c = cpu()
    assert __debug__ and not RESULT.exists() and not MODEL.exists()
    spec = roster.collected(pin, ("teach.gz", "teach.bin"))
    opening = perf_counter()
    obs, n, y = counts(spec)
    extraction = perf_counter() - opening
    individual = {}
    blob = dict(schema="ilm.region.equality.1", models={})
    for name in METHODS:
        m = perf_counter()
        loss = Loss(obs, n, y, mode=name)
        trained, record = loss.fit()
        elapsed = perf_counter() - m
        del loss
        individual[name] = record | dict(seconds=elapsed)
        blob["models"][name] = dict(columns=columns(name), coefficient=trained.coefficient)
        print(
            name, elapsed, record["iterations"], record["objective"], record["gradient_linf"], flush=True
        )
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as t:
        dest = Path(t) / MODEL.name
        dest.write_text(json.dumps(blob, indent=2, allow_nan=False) + "\n")
        weights = sha(dest)
        for name in METHODS:
            assert (
                Ranker.load(dest, weights, mode=name).coefficient == blob["models"][name]["coefficient"]
            )
        assert dest.stat().st_size < 65536
        cost = receipt(c, start)
        assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
        dest.rename(MODEL)
    write(
        RESULT,
        dict(
            inputs=pin,
            weights=weights,
            bytes=MODEL.stat().st_size,
            source=code(),
            count=len(y),
            candidates=len(obs),
            extraction=extraction,
            fit=individual,
            cost=cost,
        ),
    )
    print(sha(RESULT), cost, weights)


if __name__ == "__main__":
    main(*sys.argv[1:])
