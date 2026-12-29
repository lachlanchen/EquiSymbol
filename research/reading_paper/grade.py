"""Compare source-projected shape streams and the existing scanner."""

from base64 import b64decode
from collections import Counter
import sys
import numpy as np

from research.reading_on.grade import distance
from . import study as s, seal
from .study import c, o

SCORES = "scores.gz"


def bits(values):
    return tuple(b64decode(x, validate=True) for x in values)


def score(answer, refs, first):
    if answer["stop"] != "eos":
        return dict(best=0, exact=0, edit=0.0, best_edit=0.0)
    out = bits(answer["bits"])
    assert len(out) == answer["length"]
    scores = {r: 1 - distance(out, r) / max(len(out), len(r)) for r in refs}
    return dict(
        best=int(out in scores),
        exact=int(out == first),
        edit=scores[first],
        best_edit=max(scores.values()),
    )


def compare(row, ref):
    key = row["key"]
    assert (ref["panel"], ref["i"]) == (key["panel"], key["i"])
    refs = [tuple(s.release.units(x)) for x in bits(ref["alternatives"])]
    first = tuple(s.release.units(b64decode(ref["canonical"], validate=True)))
    assert all(refs) and first and first in refs
    a = row["arms"]["anonymous"]
    scores = {}
    for arm, item in row["arms"].items():
        scores[arm] = dict(
            **score(item, refs, first),
            ms=item["ms"],
            stop=item["stop"],
            same=int(
                a["stop"] == item["stop"] and bits(a["bits"]) == bits(item["bits"])
            ),
        )
    return dict(
        key=key,
        scores=scores,
        batch=all(row["batch"][k] == a[k] for k in ("display", "stop", "length")),
    )


def results(rows, rng):
    assert len(rows) == s.SAMPLES and [r["key"]["i"] for r in rows] == list(
        range(s.SAMPLES)
    )
    metrics = ("best", "exact", "edit", "best_edit", "same")
    x = {}
    totals = {}
    for arm in s.SCENES:
        answers = [r["scores"][arm] for r in rows]
        x[arm] = np.array([[a[k] for k in metrics] for a in answers])
        times = np.array([a["ms"] for a in answers])
        totals[arm] = dict(
            best=int(x[arm][:, 0].sum()),
            exact=int(x[arm][:, 1].sum()),
            edit=float(x[arm][:, 2].mean()),
            best_edit=float(x[arm][:, 3].mean()),
            same=int(x[arm][:, 4].sum()),
            stops=dict(Counter(a["stop"] for a in answers)),
            median_ms=float(np.median(times)),
            p95_ms=float(np.quantile(times, 0.95)),
            seconds=float(times.sum() / 1000),
        )
    idx = rng.integers(0, s.SAMPLES, (10000, s.SAMPLES))
    differences = {}
    for name in ("legacy", "anonymous"):
        d = x["registered"] - x[name]
        dis = d[idx].mean(axis=1)
        q = np.quantile(dis, [0.025, 0.975], axis=0)
        differences[name] = {
            k: dict(
                mean=float(v.mean()),
                lo=float(lo),
                hi=float(hi),
                gains=int((v > 0).sum()),
                losses=int((v < 0).sum()),
            )
            for k, v, lo, hi in zip(metrics, d.T, *q, strict=True)
        }
    return dict(
        n=s.SAMPLES,
        batch_mismatches=sum(not row["batch"] for row in rows),
        arms=totals,
        registered_minus=differences,
    )


def decision(cuts, summary, verified):
    coverage = all(
        20 * cuts[p][view]["correct"] >= 19 * cuts[p][view]["pairs"]
        for p in o.PANELS
        for view in ("plain", "colour")
    )
    same = all(
        20 * summary[p]["arms"]["registered"]["same"] >= 19 * s.SAMPLES
        for p in o.PANELS
    )
    improved = all(
        summary[p]["registered_minus"]["legacy"]["best_edit"]["lo"] > 0
        and summary[p]["arms"]["registered"]["best"]
        >= summary[p]["arms"]["legacy"]["best"]
        for p in o.PANELS
    )
    clean = cuts["screen"]["activated"] == 0
    return dict(
        two_fields=coverage,
        answer_identity=same,
        physical=verified,
        advantage=improved,
        no_unrelated=clean,
        opt_in=coverage and same and improved and verified and clean,
    )


def main(pin):
    t, b = s.start(
        "result",
        s.R / "grade.py",
        s.R / "seal.py",
        o.R / "grade.py",
        s.path("seal"),
        s.path("optical"),
    )
    meta = s.read("seal", pin)
    opt = s.read("optical", meta["optical"])
    assert meta["all_verified"] and meta["requests"] == 384
    roster = o.read("roster", s.SOURCES)
    selected = list(c.consume(s.W / seal.FILE, meta["files"][seal.FILE]))
    by = {
        (x["panel"], x["i"]): x
        for x in o.content(roster, "targets.gz")
        if x["i"] < s.SAMPLES
    }
    assert len(by) == len(selected) == 128
    scores = [
        compare(row, by.pop((row["key"]["panel"], row["key"]["i"]))) for row in selected
    ]
    assert not by
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    summary = {
        p: results([x for x in scores if x["key"]["panel"] == p], rng) for p in o.PANELS
    }
    choice = decision(opt["summary"], summary, meta["all_verified"])
    files = {SCORES: c.rows(s.W / SCORES, scores)}
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        files=files,
        points=summary,
        decision=choice,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
