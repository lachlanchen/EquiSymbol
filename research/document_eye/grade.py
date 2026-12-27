"""Answer quality is evaluated on isolated emitted ink after the joint seal."""

from collections import Counter
import sys
import unicodedata
import numpy as np
from . import raw, pathways as p, study as z, evidence as e, atlas as a, correspond
from .study import c

METRICS = ("lcs", "bag", "normalized", "literal", "address")
CHECKS = "observations.gz"


def open_both(pin):
    seal = z.read("seal", pin)
    assert seal["verified"]
    release = z.read("write", seal["write"])
    assert release["files"] == seal["files"] and set(release["files"]) == {
        e.BANK,
        e.SCORES,
        e.RECORD,
    }
    e.compare(release["models"])
    for name in release["files"]:
        z.file(release, name)
    source = z.read("reservation", seal["sample"])
    assert seal["sample"] == release["reservation"] and seal["photos"] == len(
        source["cases"]
    )
    z.file(source, "sample.zip")
    units = e.units(source)
    return release, source, units


def truth(source, units):
    required = {r["i"]: r for r in units}
    selected = {}
    for i, sha, doc in raw.rows(z.source(source["archive"]), "dev"):
        u = required.get(i)
        if u is None:
            continue
        assert u["row"] == sha and c.digest(doc["id"]) == u["qid"]
        selected[u["index"]] = doc
    assert len(selected) == len(required) == len(units)
    return selected


def normalize(text):
    return "".join(
        q for q in unicodedata.normalize("NFKC", text).lower() if q.isalnum()
    )


def lcs(predicted, target):
    """Bit-parallel longest common subsequence; big integers are exact."""
    columns = {}
    for index, g in enumerate(target):
        columns[g] = columns.get(g, 0) | (1 << index)
    row = 0
    for g in predicted:
        union = row | columns.get(g, 0)
        row = union & ~(union - ((row << 1) | 1))
    return row.bit_count()


def evaluate(pred, reference, credit, n, required):
    x = normalize(pred)
    y = normalize(reference)
    length = max(1, len(x) + len(y))
    return dict(
        lcs=2 * lcs(x, y) / length,
        bag=2 * sum((Counter(x) & Counter(y)).values()) / length,
        normalized=int(bool(x) and x == y),
        literal=int(bool(pred) and pred == reference),
        address=2 * credit / max(1, n + required),
        characters=len(x),
        ordered=lcs(x, y),
        literal_length=len(pred),
        sites=n,
        correct=credit,
        parts=c.digest(pred),
    )


def summarize_grades(rows):
    primary = p.id_of("predict", "normal", "grid")
    keys = [p.id_of(*parts) for parts in p.conditions()]
    stats = {
        k: {
            v: np.asarray([r["grades"][k][v] for r in rows], dtype=float)
            for v in METRICS
        }
        for k in keys
    }
    draws = np.random.default_rng(z.SEED).integers(0, len(rows), (10000, len(rows)))
    averages = {}
    intervals = {}
    for k in keys:
        values = stats[k]
        inds = [r["grades"][k] for r in rows]
        averages[k] = {name: float(vec.mean()) for name, vec in values.items()}
        averages[k].update(
            literal_hits=int(values["literal"].sum()),
            normalized_hits=int(values["normalized"].sum()),
            returned=sum(d["sites"] > 0 for d in inds),
            mean_length=np.mean([d["sites"] for d in inds]).item(),
            median_length=np.median([d["sites"] for d in inds]).item(),
            multiple=sum(d["runs"] > 1 for d in inds),
        )
        intervals[k] = {}
        for name, vec in values.items():
            diff = stats[primary][name] - vec
            lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
            intervals[k][name] = dict(
                delta=float(diff.mean()),
                low=float(lo),
                high=float(hi),
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )

    def hit(k, metric="lcs"):
        return intervals[k][metric]["low"] > 0

    common = all(
        hit(k) for k in ("transfer", "predict/other_q/grid", "predict/other_p/grid")
    )
    decision = dict(
        answers=common,
        prediction=common and hit("field/normal/grid"),
        scattered=all(hit("predict/normal/continuous", k) for k in ("address", "lcs")),
        moment=all(
            hit("predict/normal/" + k, "address") for k in ("threshold", "mean")
        ),
    )
    return dict(averages=averages, compared_to_predict=intervals, decision=decision)


def summary_sensor(rows):
    parts = sum((Counter(r["sensor"]) for r in rows), Counter())
    counts = [
        "reference",
        "predicted",
        "matched",
        "known",
        "known_matched",
        "correct",
        "isolated",
        "foreground",
        "available",
        "no_reference",
        "unknown",
    ]
    out = {k: parts.get(k, 0) for k in counts}
    out.update(
        centre_f1=correspond.f1(
            parts["matched"], parts["predicted"], parts["reference"]
        ),
        top1=parts["correct"] / max(1, parts["known_matched"]),
        top1_isolated=parts["isolated"] / max(1, parts["known_matched"]),
        attainable=parts["available"] / max(1, parts["foreground"]),
        raw_parts=sum(r["parts"] for r in rows),
        multi_part=sum(r["parts"] > 1 for r in rows),
    )
    return out


def sensor(rec, reference, unit):
    n = len(rec["frames"])
    valid = np.flatnonzero(a.valid(reference, *unit["size"]))
    matched = correspond.align(rec["coords"], reference[valid])
    okay = matched >= 0
    actual = valid[matched[okay]]
    membership = np.zeros(n, bool)
    membership[okay] = reference[actual, 5] > 0
    gold = reference[actual, 4]
    right = gold == rec["mark"][okay, 0]
    visual = gold == rec["readback"][okay]
    assert not right[gold < 0].any() and not visual[gold < 0].any()
    return membership, dict(
        reference=len(valid),
        predicted=n,
        matched=len(actual),
        known=int((reference[valid, 4] >= 0).sum()),
        known_matched=int((gold >= 0).sum()),
        correct=int(right.sum()),
        isolated=int(visual.sum()),
        foreground=int(reference[:, 5].sum()),
        available=int(membership.sum()),
        unknown=int((reference[:, 4] < 0).sum()),
    )


def grade(release, units, refs):
    table, names = a.names()
    outputs = list(z.lines(release, e.RECORD))
    with e.archive(release, e.BANK) as fh:

        def fetch(i):
            record, sha = e.load(fh, i)
            assert outputs[i]["bank"] == sha
            return record

        camera = fetch(0)
        for i, (u, output) in enumerate(zip(units, outputs, strict=True)):
            donor = fetch((i + 1) % len(units))
            doc = refs[i]
            reference = a.sites(table, doc)
            answers = doc["answer"]
            expected = "".join(answers)
            membership, details = sensor(camera, reference, u)
            details["no_reference"] = int(not normalize(expected))
            result = {}
            for k, mode, rule in p.conditions():
                key = p.id_of(k, mode, rule)
                arm = output["emitted"][key]
                sites = arm["sites"]
                moved = mode == "other_p"
                letters = (donor if moved else camera)["readback"]
                predicted = "".join(names[letters[j]] for j in sites)
                credit = int(membership[sites].sum()) if sites and not moved else 0
                result[key] = evaluate(
                    predicted, expected, credit, len(sites), details["foreground"]
                )
                result[key]["runs"] = sum(
                    i0 == 0 or j != sites[i0 - 1] + 1 for i0, j in enumerate(sites)
                )
            yield dict(
                index=i,
                source=u["sha"],
                parts=len(answers),
                expected=c.digest(expected),
                length=len(normalize(expected)),
                sensor=details,
                grades=result,
            )
            camera = donor


def main(pin):
    t, bound = p.start(
        "result", z.R / "grade.py", z.path("seal"), z.path("write"), *e.files()
    )
    release, src, units = open_both(pin)
    refs = truth(src, units)
    rows = list(grade(release, units, refs))
    stats = summarize_grades(rows)
    scores = c.rows(z.W / CHECKS, rows)
    print(stats["decision"], stats["averages"]["predict/normal/grid"], flush=True)
    z.publish(
        "result",
        t,
        bound,
        seal=pin,
        questions=len(rows),
        seed=z.SEED,
        draws=10000,
        files={CHECKS: scores},
        sensor=summary_sensor(rows),
        **stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
