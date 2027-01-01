"""Choose two common cutoffs on the held-aside training titles, with ties."""

from collections import Counter
import math
import sys
from time import perf_counter

from equisymbol.evidence_pass.model import calibrated
from research.open_reading.grade import judge
from . import study as s, sources, driver, export
from .study import c, old


LOG = "training-title-proposals.gz"
SIGNALS = ("support", "logMass")


def select(results):
    metrics = {}
    for lang in s.ORIGINS:
        here = [r for r in results if r["lang"] == lang]
        correct = [r for r in here if r["correct"]]
        assert all(r["status"] == "chosen" for r in correct)
        if len(correct) < 40:
            raise ValueError("Insufficient answerable calibration requests")
        metrics[lang] = dict(
            total=len(here),
            correct=len(correct),
            states=dict(Counter(x["status"] for x in here)),
        )
    cut = {}
    for name in SIGNALS:
        groups = [
            [r[name] for r in results if r["lang"] == lang and r["correct"]]
            for lang in s.ORIGINS
        ]
        value = calibrated(groups)
        for lang, g in zip(s.ORIGINS, groups, strict=True):
            metrics[lang][name] = dict(
                kept=sum(t >= value for t in g),
                threshold=calibrated([g]),
                ties=sum(t == value for t in g),
            )
        cut[name] = value
    return metrics, cut


def replay(rows, ask):
    start = perf_counter()
    for i, row in enumerate(rows):
        assert row["yes"] and sources.cal_title(row["group"])
        v = ask(export.typed(row["p"], row["q"]))
        raw = v.pop("eqr", None)
        if raw:
            assert v["status"] == "chosen" and all(math.isfinite(v[k]) for k in SIGNALS)
        else:
            assert v["status"] == "unavailable"
        exact = judge(v.get("answer"), row["gold"], row["lang"])["exact"]
        yield dict(uid=row["uid"], lang=row["lang"], correct=exact, **v)
        if (i + 1) % 32 == 0:
            print(
                "calibrate",
                i + 1,
                row["lang"],
                round(perf_counter() - start, 2),
                flush=True,
            )


def main(pin):
    t, b = s.begin(
        "calibration",
        s.R / "calibrate.py",
        s.R / "sources.py",
        s.E / "model.py",
        *driver.SOURCES,
        s.R / "export.py",
        old.R / "grade.py",
        old.R / "corpus.py",
        c.check(s.path("export"), pin),
    )
    src = s.read("export", pin)
    panel = s.read("reservation", src["reservation"])
    with driver.session(src["files"], src["model"]) as (ready, ask):
        files = {LOG: c.rows(s.W / LOG, replay(s.rows(panel, sources.CAL), ask))}
    results = list(s.rows(dict(files=files), LOG))
    assert Counter(x["lang"] for x in results) == panel["calibration"]
    metrics, cut = select(results)
    s.finish(
        "calibration",
        t,
        b,
        files=files,
        export=pin,
        reservation=src["reservation"],
        cut=cut,
        metrics=metrics,
        runtime=ready,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
