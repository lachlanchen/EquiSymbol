"""Joint localization and sign classification, with no target access until predictions close."""

from collections import Counter
from dataclasses import dataclass
from zipfile import ZipFile
import time
import sys

import numpy as np

from research.emit_stream_clay_order import sealed, MODES, FREEZE, PUBLIC, save
from research.train_stream_clay_order import arrange
from research.check_stream_locator import signed_rows
from research.stream_impressions import STUDY as DETECTOR
from research.stream_tablets import pictures
from research.stream_localization import retained, overlap, pairing
from research.stream_clay_order import LOCAL, PIN, verified, sha, write
from research.emit_stream_inline import cpu, receipt

DRAWS = 10000
SEED = 20261227
DIAGNOSTIC = LOCAL / "rectangles.zip"
DETAIL = LOCAL / "accuracy.json"
BUCKETS = ("absent", "singleton", "two_to_nine", "ten_or_more")
COMP = ("context", "eye")


@dataclass
class Comparison:
    label: np.ndarray
    selected: np.ndarray
    truth: np.ndarray
    inside: int
    outside: int
    hits: dict


def matches(row, annotations):
    labels = np.asarray([a["label"] - 1 for a in annotations["boxes"]], np.int64)
    assert 0 <= labels.min() and labels.max() < 240
    boxes = [a["box"] for a in annotations["boxes"]]
    x = np.asarray([g.box for g in row.original.cells], np.float64).reshape(-1, 4)
    active = retained(x, annotations["views"])
    ix = np.argsort(row.positions, kind="stable")
    ix = ix[active[ix]]
    target, output = pairing(overlap(boxes, x[ix]), at=0.5)
    take = ix[output]
    return score_pair(row, labels, take, target, len(ix), len(x) - len(ix))


def score_pair(row, labels, selected, truth, inside, outside):
    hits = {}
    assert len(set(truth)) == len(set(selected)) == len(truth)
    for k, law in row.laws.items():
        ok = np.zeros(len(labels), bool)
        ok[truth] = law.argmax(1)[selected] == labels[truth]
        hits[k] = ok
    return Comparison(labels, selected, truth, inside, outside, hits)


def frequency(count):
    return np.searchsorted([1, 2, 10], count, side="right")


def fraction(a, b):
    return a / b if b else None


def measure(row, comp, visits):
    y = comp.label
    matched = np.zeros(len(y), bool)
    matched[comp.truth] = True
    groups = frequency(visits[y])
    selected = comp.selected
    results = {}
    for name, h in comp.hits.items():
        predictions = row.laws[name][selected]
        gold = y[comp.truth]
        support = visits[gold] > 0
        prob = predictions[np.arange(len(gold)), gold][support]
        # Only the probabilistic methods have full support on fitted classes.
        pos = prob > 0
        cost = float(-np.log(prob[pos]).sum())
        top = (np.argsort(-predictions, axis=1, kind="stable")[:, :5] == gold[:, None]).any(1) & support
        if name in ("nearest", "frequent"):
            top = h[comp.truth]
        else:
            assert pos.all() and (top >= h[comp.truth]).all()
        results[name] = dict(
            exact=int(h.sum()),
            top5=int(top.sum()),
            positive=int(pos.sum()),
            nats=cost,
            by_frequency={k: int(h[groups == i].sum()) for i, k in enumerate(BUCKETS)},
        )
        assert not h[groups == 0].any()
    flips = {}
    for k, v in comp.hits.items():
        cut = comp.hits["context"]
        flips[k] = dict(
            gains=int((cut & ~v).sum()),
            losses=int((~cut & v).sum()),
            both=int((cut & v).sum()),
            neither=int((~cut & ~v).sum()),
        )
    return dict(
        name=row.identity,
        accepted=row.accepted,
        targets=len(y),
        inside=comp.inside,
        outside=comp.outside,
        matched=len(selected),
        supported=int(((groups > 0) & matched).sum()),
        by_frequency={
            k: dict(targets=int((groups == i).sum()), matched=int(((groups == i) & matched).sum()))
            for i, k in enumerate(BUCKETS)
        },
        flips=flips,
        methods=results,
    )


def pooled(rows):
    def sumkey(key):
        return sum(r[key] for r in rows)

    totals = {k: sumkey(k) for k in ("targets", "inside", "outside", "matched", "supported")}
    totals["detected"] = totals["inside"] + totals["outside"]
    groups = {
        b: {k: sum(r["by_frequency"][b][k] for r in rows) for k in ("targets", "matched")}
        for b in BUCKETS
    }
    flips = {
        k: {f: sum(r["flips"][k][f] for r in rows) for f in ("gains", "losses", "both", "neither")}
        for k in MODES
    }
    methods = {}
    for name in MODES:
        ms = [r["methods"][name] for r in rows]
        n = sum(m["exact"] for m in ms)
        v = dict(
            exact=n,
            recall=fraction(n, totals["targets"]),
            precision=fraction(n, totals["inside"]),
            given_match=fraction(n, totals["matched"]),
            conditional=fraction(n, totals["supported"]),
            by_frequency={b: sum(m["by_frequency"][b] for m in ms) for b in BUCKETS},
        )
        if name not in ("nearest", "frequent"):
            k = sum(m["top5"] for m in ms)
            v.update(
                top5=k,
                top5_given_support=fraction(k, totals["supported"]),
                nats_given_support=fraction(sum(m["nats"] for m in ms), totals["supported"]),
            )
        methods[name] = v
    return dict(photos=len(rows), **totals, by_frequency=groups, methods=methods, context_vs=flips)


def contrast(rows):
    """For each draw, divide by the full number of annotated signs in the resampled photos."""
    ids = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(rows), size=(DRAWS, len(rows)))
    n = np.array([r["targets"] for r in rows])
    exposure = n[ids].sum(1)
    assert exposure.min() > 0
    diffs = {}
    for a in COMP:
        for b in MODES:
            if a == b:
                continue
            d = np.array([r["methods"][a]["exact"] - r["methods"][b]["exact"] for r in rows])
            samples = d[ids].sum(1) / exposure
            diffs[a + "-" + b] = dict(
                change=int(d.sum()),
                delta=float(d.sum() / n.sum()),
                ci=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
    return diffs


def decision(diffs):
    def beats(name, controls):
        return all(diffs[name + "-" + k]["ci"][0] > 0 for k in controls)

    use_context = beats("context", ("eye", "exchange"))
    rule = "context" if use_context else "eye"
    show = beats(rule, ("frequent", "nearest"))
    return dict(
        use_context=use_context, candidate=rule, beats_simple=show, proposed=rule if show else None
    )


def summarize(rows):
    scores = pooled(rows)
    kept = pooled([r for r in rows if r["accepted"]])
    delta = contrast(rows)
    return dict(all=scores, admitted=kept, differences=delta)


def run(pin, locator_grade):
    since = time.perf_counter()
    c = cpu()
    if PUBLIC.exists() or DETAIL.exists() or DIAGNOSTIC.exists():
        raise FileExistsError("Already measured")
    study, records, release = sealed(pin)
    timing = Counter(study.seconds)
    original = verified(DETECTOR / "result.json", locator_grade)
    assert original["native"] == release["locator"]
    # First release-specific annotation join.
    refs = signed_rows("test")
    scores = [measure(r, matches(r, refs[r.identity]), study.visits) for r in records]
    auto = summarize(scores)
    baseline = original["tables"][release["detector"]]["0.5"]["observed"]
    assert auto["all"]["targets"] == 2900 and auto["all"]["matched"] == baseline["matches"]
    assert auto["all"]["inside"] == baseline["inside"] and auto["all"]["outside"] == baseline["outside"]
    rule = decision(auto["differences"])
    rule["locator_pass"] = all(original["criteria"][k] for k in ("automatic_admission", "localization"))
    rule["automatic"] = rule["proposed"] if rule["locator_pass"] else None
    # Geometry-only diagnostic. Only the frozen automatic panel is allowed to select the model.
    t = time.perf_counter()
    data = []
    labels = []
    for (name, image), r in zip(pictures("test", PIN), records, strict=True):
        assert name == r.identity
        source, y, _ = arrange(name, image, refs[name])
        assert all(cell.rgba == image.crop(cell.box).convert("RGBA").tobytes() for cell in source.cells)
        labels.append(y)
        data.append(study.apply(name, source, r.accepted, np.arange(len(y))))
    study.swap(data)
    extra = []
    with ZipFile(DIAGNOSTIC, "x") as f:
        for i, (row, y) in enumerate(zip(data, labels, strict=True)):
            save(f, i, row, study)
            ids = np.arange(len(y))
            comp = score_pair(row, y, ids, ids, len(ids), 0)
            extra.append(measure(row, comp, study.visits))
    comparison = summarize(extra)
    assert (
        comparison["all"]["matched"] == 2900
        and comparison["all"]["by_frequency"].keys() == auto["all"]["by_frequency"].keys()
    )
    assert all(
        comparison["all"]["by_frequency"][k]["targets"] == auto["all"]["by_frequency"][k]["targets"]
        for k in BUCKETS
    )
    write(DETAIL, dict(automatic=scores, diagnostic=extra))
    assert sha(FREEZE) == pin
    write(
        PUBLIC,
        dict(
            freeze=pin,
            locator_result=locator_grade,
            seed=SEED,
            draws=DRAWS,
            automatic=auto,
            decision=rule,
            diagnostic=comparison,
            details=sha(DETAIL),
            rectangles=sha(DIAGNOSTIC),
            diagnostic_cost=study.seconds - timing,
            diagnostic_wall=time.perf_counter() - t,
            resources=receipt(c, since),
            grader=sha("research/grade_stream_clay_order.py"),
        ),
    )
    print(sha(PUBLIC), rule)
    for k in (auto, comparison):
        print(
            k["all"]["targets"],
            k["all"]["matched"],
            {a: b["exact"] for a, b in k["all"]["methods"].items()},
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
