"""Count scores from original answers, replaying the resampling in matrix form."""

from statistics import median
import sys
import numpy as np
import orjson

from research.ink_translation import emit as original, audit as reference
from . import study as s, grade, emit
from .study import c, trained


def compare(rows, quantities, summary):
    n = len(rows)
    assert n == summary["segments"]
    docs = sorted({r["group"] for r in rows})
    assert len(docs) == summary["documents"]
    methods = ["same", "dense", "fresh", "archived", "lexical"]
    idx = np.array([docs.index(v["group"]) for v in rows])
    rng = np.random.Generator(np.random.PCG64(30270227))
    raw = rng.integers(0, len(docs), size=(10000, len(docs)))
    votes = np.stack([np.bincount(r, minlength=len(docs)) for r in raw])
    multiple = votes[:, idx].astype(np.float64)
    scale = multiple.sum(axis=1)
    worst = 0.0
    for i, label in enumerate(("order", "pooled")):

        def observed(name):
            return np.array([z[name][i] for z in quantities])

        for m in methods:
            values = observed(m)
            target = summary["score"][m]
            assert abs(float(values.mean()) - target[label]) < 1e-12
        tests = summary["comparisons"][label]
        assert {m + "_vs_" + m + "_other" for m in methods} <= tests.keys()
        for k, v in tests.items():
            x, y = k.split("_vs_")
            delta = observed(x) - observed(y)
            samples = multiple @ delta / scale
            difference = [
                abs(a - b)
                for a, b in zip(
                    [
                        float(delta.mean()),
                        reference.pct(samples, 25),
                        reference.pct(samples, 975),
                    ],
                    [v["mean"], *v["ci"]],
                    strict=True,
                )
            ]
            worst = max([worst] + difference)
    assert worst < 1.0e-12
    return worst


def verify_gate(panels, pack, metric, decision):
    old = panels["typeset"]
    new = panels["screen"]

    def low(z, k):
        return z["comparisons"][metric]["fresh_vs_" + k]["ci"][0]

    output = old["score"]["fresh"]
    fits = (
        pack["qualified"]
        and pack["writer"]["size"] < 83886080
        and output[metric] >= 0.25
        and output["complete"] * 20 >= old["segments"] * 19
        and low(old, "fresh_other") > 0.12
        and min(low(old, "archived"), low(old, "dense")) > -0.015
        and min(low(new, "archived"), low(new, "dense")) > -0.025
        and old["times_ms"]["entire"]["p50"] < 4.0e3
    )
    assert fits == decision["pending_application"] and decision["coverage"] == (
        new["documents"] >= 24
    )
    assert decision["interaction"] == (low(new, "fresh_other") > 0)


def main(pin):
    t, b = s.begin(
        "audit",
        c.check(s.path("score"), pin),
        s.R / "audit.py",
        s.R / "emit.py",
        s.R / "grade.py",
        trained.R / "audit.py",
        trained.R / "emit.py",
        trained.R / "read.py",
    )
    result = s.read("score", pin)
    release = s.read("outputs", result["outputs"])
    pack = s.read("export", result["export"])
    proof = s.read("verification", result["verification"])
    assert proof["checked"] and proof["outputs"] == result["outputs"]
    for k in (emit.RECORDS, emit.PACKETS):
        s.file(release, k)
    assert s.file(pack, s.PACKAGE).stat().st_size == pack["writer"]["size"]
    prev = trained.read("outputs", release["prior"])
    lookup = {
        tuple(r["runs"]): r["answers"] for r in trained.rows(prev, original.OUTPUT)
    }
    photos = {}
    raw = {}
    for x, (y, _, _) in zip(
        s.rows(release, emit.RECORDS), emit.sources(pack), strict=True
    ):
        p = x["panel"], x["order"]
        assert p not in raw and p == (y["panel"], y["order"])
        photos[p] = x
        actions = lookup.get(tuple(y["picture"]["runs"]), {})

        def value(name):
            if name in ("same", "fresh", "dense"):
                return x[name] if x[name]["status"] == "ready" else None
            return actions.get("original" if name == "lexical" else pack["arm"])

        raw[p] = {
            k: value(k) for k in ("same", "fresh", "dense", "archived", "lexical")
        }
    labels = [
        orjson.loads(line)
        for line in c.check(trained.WIN, trained.LABELS).read_bytes().splitlines()
    ]
    rows = list(s.rows(result, grade.LEDGER))
    n = 0
    peak = 0.0
    intervals = 0
    points = 0
    for name, study, _, records in emit.material(pack)[1]:
        ids = list(trained.rows(study, records))
        address = {item["key"]: item["order"] for item in ids}
        panel = [q for q in rows if q["panel"] == name]
        observed = []
        detailed = []
        for x, y in zip(panel, ids, strict=True):
            n += 1
            donor = address[y["donor"]]
            assert (
                x["order"] == y["order"]
                and x["group"] == y["group"]
                and x["donor"] == donor
            )
            match = labels[y["ordinal"]]
            assert c.digest(match["target"]) == y["target"]
            scores = {}
            for index, suffix in ((y["order"], ""), (donor, "_other")):
                response = raw[name, index]
                for k, p in response.items():
                    m = k + suffix
                    v = p["text"] if p else ""
                    scores[m] = reference.overlap(v, match["target"])
                    a = x["methods"][m]
                    for aa, bb in zip(
                        scores[m], [a["order"], a["pooled"]], strict=True
                    ):
                        assert abs(aa - bb) < 1e-12
                        peak = max(peak, abs(aa - bb))
                    assert a["complete"] == bool(
                        p and p["stop"] == "eos" and reference.compact(v)
                    )
                    points += 1
            observed.append(scores)
            detailed.append(photos[name, y["order"]])
        summary = result["panels"][name]
        peak = max(peak, compare(panel, observed, summary))
        intervals += sum(len(w) for w in summary["comparisons"].values())
        valid = [
            q
            for q in detailed
            if q["fresh"]["status"] == q["dense"]["status"] == "ready"
        ]
        assert (
            median(1000 * q["elapsed_s"] for q in valid)
            == summary["times_ms"]["entire"]["p50"]
        )
        for k in raw[name, panel[0]["order"]]:
            stops = sum(
                bool(r and r["stop"] == "eos" and reference.compact(r["text"]))
                for r in [raw[name, q["order"]][k] for q in detailed]
            )
            assert stops == summary["score"][k]["complete"]
    for metric, gate in result["gates"].items():
        verify_gate(result["panels"], pack, metric, gate)
    assert n == len(raw) == len(rows)
    print(n, points, intervals, peak, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        export=result["export"],
        outputs=result["outputs"],
        segments=n,
        overlaps=points,
        intervals=intervals,
        max_error=peak,
        decision=result["gates"]["order"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
