"""One strictly convex training problem for each registered view of the questions."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
from equisymbol.marked_paragraphs import measure as m
from . import observe, optimize, study as s
from .study import c


def restore(doc, k):
    path = k + ".npz"
    return m.Measure.load(k, s.file(doc, path), doc["files"][path])


def main(pin):
    t, b = s.begin(
        "fit",
        s.R / "fit.py",
        s.R / "observe.py",
        s.R / "capture.py",
        c.check(s.path("observe"), pin),
    )
    doc = s.read("observe", pin)
    inputs = s.read("capture", doc["capture"])
    training = []
    tally = Counter()
    for row, pair in observe.read(doc):
        if row["role"] != "fit":
            assert row["targets"] is None
            continue
        if row["status"] != "usable":
            assert pair == [None, None]
            continue
        assert all(v is not None for v in pair)
        training.append(list(zip(pair, row["targets"], strict=True)))
        tally[row["lang"]] += 1
    assert len(training) == inputs["pairs"] >= 1600
    reports = {}
    files = {}
    for method in m.FITTED:
        tick = perf_counter()
        parts, choices = optimize.stack(training, method)
        fit = optimize.Fit(parts, choices, method == "pair")
        answer, stats = fit.learn(method)
        assert stats["weights"] == observe.WIDTH
        files[method + ".npz"] = c.install(s.W / (method + ".npz"), answer.save)
        stats.update(
            seconds=perf_counter() - tick,
            bytes=(s.W / (method + ".npz")).stat().st_size,
        )
        assert np.array_equal(answer.weight, restore(dict(files=files), method).weight)
        assert np.array_equal(answer.scale, restore(dict(files=files), method).scale)
        print(
            method,
            stats["objective"],
            stats["gradient"],
            stats["iterations"],
            stats["seconds"],
            flush=True,
        )
        reports[method] = stats
        del fit, parts
    u, v = [restore(dict(files=files), k) for k in ("change", "pair")]
    assert np.array_equal(u.scale, v.scale)
    s.finish(
        "fit",
        t,
        b,
        observation=pin,
        capture=doc["capture"],
        training=tally,
        models=reports,
        files=files,
        heads=observe.WIDTH,
        pairs=len(training),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
