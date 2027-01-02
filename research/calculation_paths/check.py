"""Recount using a separate literal parser, explicit completions and group multiplicities."""

from collections import Counter
import sys
import numpy as np

from research.written_numbers import check as other
from . import study as s, panel, grade, emit
from .study import c


def field(out):
    if out["stop"] != "eos" or out["text"].count("|") != 1:
        return None
    try:
        return other.literal(out["text"].partition("|")[2])
    except ValueError:
        return None


def resolve(labels):
    scores = Counter(x for x in labels if x is not None)
    if not scores:
        return 0
    high = max(scores.values())
    return next(i for i, x in enumerate(labels) if scores[x] == high)


def certificate(values):
    selected = resolve(values)
    for k in range(1, len(values) + 1):
        observed = values[:k]
        types = [*set(observed), None, object()]
        if all(resolve(observed + [t] * (len(values) - k)) == selected for t in types):
            return dict(
                index=selected,
                prefix=k,
                valid=sum(x is not None for x in values),
                support=values.count(values[selected])
                if values[selected] is not None
                else 0,
                unique=len(set(values) - {None}),
            )
    raise AssertionError("Full ballot failed")


def fixed(question, label, row, ledger):
    assert question["key"] == label["key"] == row["key"] == ledger["key"]
    assert (
        ledger["group"] == question["group"] and ledger["corpus"] == question["corpus"]
    )
    assert ledger["overlap"] == question["fit_overlap"]
    target = other.literal(label["answer"])

    def one(a):
        return other.audit(dict(answers={"work": a}), "work", target)

    seq = row["paths"]
    assert len(seq) in (0, 9)
    decision = certificate(list(map(field, seq))) if seq else None
    assert decision == row["choice"] == ledger["selection"]
    first = seq[0] if seq else None
    chosen = seq[decision["index"]] if seq else None
    assert ledger["chosen"] == (chosen["output"] if chosen else None)
    assert int(first == chosen) == ledger["unchanged"]
    assert ledger["accepted"] == bool(chosen and chosen["stop"] == "eos")
    assert ledger["status"] == row["status"]
    assert [one(v) for v in seq] == ledger["paths"]
    for k, v in [("initial", first), ("vote", chosen), ("single", row["ordinary"])]:
        assert one(v) == ledger["results"][k]
    for key in ("joint", "exact"):
        assert ledger["oracle"][key] == int(any(v[key] for v in ledger["paths"]))


def compare(items, report):
    assert len(items) == report["requests"]
    assert sum(q["overlap"] for q in items) == report["overlap"]
    for arm in ("initial", "single", "vote"):
        tot = Counter()
        for q in items:
            tot.update(q["results"][arm])
        assert dict(tot) == report["arms"][arm]
    oracle = Counter()
    observations = Counter()
    for q in items:
        oracle.update(q["oracle"])
        for path in q["paths"]:
            observations.update(path)
    assert dict(oracle) == report["possible"]
    assert dict(observations) == report["sample_totals"]
    votes = [q["selection"] for q in items if q["selection"] is not None]
    for result, key in (
        ("support", "support"),
        ("prefix", "prefix"),
        ("positions", "index"),
    ):
        assert Counter(str(v[key]) for v in votes) == report[result]
    assert sum(v["prefix"] for v in votes) == report["necessary"]
    assert (
        report["paths"] == len(votes) * 9 == report["necessary"] + report["skippable"]
    )
    groups = list(dict.fromkeys(r["group"] for r in items))
    assert report["groups"] == len(groups)
    indexes = np.array([groups.index(q["group"]) for q in items])
    # Stream the draws into histograms of multiplicities.
    rng = np.random.default_rng(30270601)
    total = len(groups)
    weight = np.zeros((10000, total), dtype=np.int16)
    for lo in range(0, len(weight), 100):
        np.add.at(
            weight[lo : lo + 100],
            (np.arange(100)[:, None], rng.choice(total, (100, total))),
            1,
        )
    denom = weight @ np.bincount(indexes)
    difference = 0.0
    for k, d in report["differences"].items():
        key, field = k.split("_")
        effects = [
            q["results"]["vote"][field] - q["results"][key][field] for q in items
        ]
        assert effects.count(1) == d["gains"] and effects.count(-1) == d["losses"]
        sums = np.zeros(total, dtype=np.int64)
        np.add.at(sums, indexes, effects)
        draws = (weight @ sums) / denom
        lo, hi = np.percentile(draws, [2.5, 97.5])
        difference = max(
            difference,
            abs(lo - d["lower"]),
            abs(hi - d["upper"]),
            abs(np.mean(effects) - d["difference"]),
        )
    assert difference < 1e-12
    return difference


def main(pin):
    t, b = s.begin(
        "check",
        *grade.CODE,
        "research/written_numbers/check.py",
        s.R / "check.py",
        c.check(s.path("grade"), pin),
    )
    doc = s.read("grade", pin)
    origin = s.read("panel", doc["panel"])
    answers = s.read("emit", doc["emit"])
    ledger = list(s.rows(doc, grade.DATA))
    for bundle in zip(
        s.rows(origin, panel.QUESTIONS),
        s.rows(origin, panel.LABELS),
        s.rows(answers, emit.REPLIES),
        ledger,
        strict=True,
    ):
        fixed(*bundle)
    assert len(ledger) == 1969
    groups = doc["sections"]
    drift = max(
        compare([q for q in ledger if q["corpus"] == k], v) for k, v in groups.items()
    )
    drift = max(
        drift,
        compare(
            [q for q in ledger if q["corpus"] == "main" and not q["overlap"]],
            doc["main_without_overlap"],
        ),
    )
    for field in ("exact", "joint"):
        main = groups["main"]["differences"]["initial_" + field]["lower"]
        controls = [
            v["differences"]["initial_" + field]["difference"]
            for k, v in groups.items()
            if k != "main"
        ]
        assert (main > 0 and min(controls) >= -0.03) == doc["decisions"][field]
    assert doc["eligible"] == all(doc["decisions"].values())
    print("checked", len(ledger), drift, doc["eligible"], flush=True)
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        requests=len(ledger),
        eligible=doc["eligible"],
        maximum=float(drift),
        paths=sum(len(r["paths"]) for r in ledger),
        intervals=16,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
