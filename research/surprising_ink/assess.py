"""Measure full printed-sentence correctness, with and without an instruction to edit."""

from collections import defaultdict
from functools import lru_cache
import sys
from time import perf_counter

import cv2
import numpy as np

from . import emit, study as s
from .study import c
from equisymbol.visual_dialogue import gap_decision as g

LEDGER = s.W / "sentence-scores.jsonl.gz"
ENDPOINTS = ("free", "required")
DRAWS = 10000
MODELS = list(g.ARMS)
KEYS = [(arm, end) for arm in MODELS for end in ENDPOINTS]
COLUMNS = (
    "total",
    "dirty",
    "one",
    "misaligned",
    "unprintable",
    "exact",
    "changed",
    "true",
    "false",
    "miss",
    "wrong",
    "reversible",
    "agree",
    "guess_site",
    "guess_word",
)


def unique_substitution(x, y):
    if len(x) != len(y):
        return None
    k = None
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        if a != b:
            if k is not None:
                return None
            k = i
    return k


def conditions(x, y, source_ink, target_ink, answer, forced, site, decode):
    matching = source_ink is not None and target_ink is not None
    out = answer["forced" if forced else "output"] if answer else None
    error = x != y
    changed = source_ink is not None and out is not None and out != source_ink
    exact = matching and out == target_ink and len(x) == len(y)
    offer = answer["offer"] if answer else None
    proposed = site is not None and offer is not None and offer["site"] == site
    guess = proposed and target_ink is not None and answer["forced"] == target_ink
    agree = False
    if decode is not None:
        h = decode.copy()
        if changed:
            h[offer["site"]] = offer["address"]
        agree = "".join(h) == y
    return [
        int(v)
        for v in (
            1,
            error,
            site is not None,
            len(x) != len(y),
            not matching,
            exact,
            changed,
            changed and exact and error,
            changed and not error,
            error and not changed,
            changed and error and not exact,
            decode is not None,
            agree,
            proposed,
            guess,
        )
    ]


def score(rec, source, target, face, recognise, palette):
    x = source["source"]
    y = target["target"]
    if (
        rec["id"] != source["id"]
        or rec["id"] != target["id"]
        or rec["face"] != face
        or rec["id"] != c.digest(f'{target["domain"]}/{target["index"]}/' + x)
    ):
        raise ValueError("Source and target not aligned")
    original = rec.get("source")
    site = unique_substitution(x, y)
    decoded = None
    goal = None
    try:
        source_view = tuple(palette.chars[i] for i in rec.get("addresses", ()))
        printed = g.print_cells(y, face)
        goal = emit.impression(printed)
        if (
            "".join(source_view) == x
            and "" not in source_view
            and "".join(palette.chars[recognise(ch, face)] for ch in y) == y
        ):
            decoded = list(source_view)
    except (OSError, ValueError):
        if goal is not None:
            raise
    values = []
    for tag, end in KEYS:
        live = rec.get("arms", {}).get(tag)
        response = live
        if decoded is not None and live and live["offer"]:
            suggestion = live["offer"].copy()
            suggestion["address"] = palette.chars[suggestion["address"]]
            response = live | {"offer": suggestion}
        values.append(
            conditions(x, y, original, goal, response, end == "required", site, decoded)
        )
    return dict(
        id=rec["id"],
        domain=target["domain"],
        group=original or c.digest(x),
        face=face,
        nonshort=len(s.norm(x)) >= 8,
        readings=values,
    )


def ratio(a, b):
    return a / b if b else None


def statistics(vals):
    w = {k: int(x) for k, x in zip(COLUMNS, vals, strict=True)}
    errors = w["dirty"]
    correct = w["true"]
    acts = w["changed"]
    if (
        acts != correct + w["false"] + w["wrong"]
        or errors != w["miss"] + w["wrong"] + correct
    ):
        raise ArithmeticError("Edit partition is not exhaustive")
    return w | dict(
        accuracy=ratio(w["exact"], w["total"]),
        precision=ratio(correct, acts),
        recall=ratio(correct, errors),
        f1=ratio(2 * correct, errors + acts),
        harmful=ratio(w["false"], w["total"] - errors),
        transcription=ratio(w["agree"], w["reversible"]),
        location=ratio(w["guess_site"], w["one"]),
        single=ratio(w["guess_word"], w["one"]),
    )


def row_stats(array):
    out = defaultdict(dict)
    for (arm, end), vals in zip(KEYS, array.sum(0), strict=True):
        out[end][arm] = statistics(vals)
    return dict(out)


def rates(totals):
    # Only two columns per endpoint can change its numerator and denominator.
    top = totals[:, :, 0]
    denom = totals[:, :, 1]
    return np.divide(
        2.0 * top, denom, out=np.zeros_like(denom, dtype="float64"), where=denom != 0
    )


def compact(views):
    return np.stack(
        (
            views[:, :, COLUMNS.index("true")],
            views[:, :, COLUMNS.index("dirty")] + views[:, :, COLUMNS.index("changed")],
        ),
        axis=-1,
    )


def cluster(view, names):
    labs, reverse = np.unique(names, return_inverse=True)
    shape = (len(labs), len(KEYS), 2)
    sub = np.zeros(shape, dtype=np.float64)
    np.add.at(sub, reverse, compact(view))
    return sub


def bootstrap(pools, seed=s.SEED, draws=DRAWS):
    """Resample physical inputs inside domain. Repeated items travel together."""
    rng = np.random.Generator(np.random.PCG64(seed))
    sums = np.zeros((draws, len(KEYS), 2))
    for table in pools:
        n = len(table)
        if not n:
            continue
        for i in range(0, draws, 64):
            b = min(draws - i, 64)
            ids = rng.integers(n, size=(b, n), dtype=np.int32)
            ids += n * np.arange(b, dtype=np.int32)[:, None]
            counts = np.bincount(ids.ravel(), minlength=n * b).reshape(b, n)
            sums[i : i + b] += (counts @ table.reshape(n, -1)).reshape(b, len(KEYS), 2)
    return rates(sums)


def bounds(rows):
    parts = []
    data = []
    by = {}
    for domain in s.DOMAINS:
        same = [row for row in rows if row["domain"] == domain]
        matrix = np.asarray([row["readings"] for row in same], dtype=np.int64)
        labels = [row["group"] for row in same]
        table = cluster(matrix, labels)
        parts.append(table)
        data.append(matrix)
        by[domain] = dict(
            sources=len(table), rows=len(matrix), scores=row_stats(matrix)
        )
    all_rows = np.concatenate(data)
    total = row_stats(all_rows)
    obs = rates(compact(all_rows).sum(0, keepdims=True))[0]
    trials = bootstrap(parts)
    effects = {}
    for end in ENDPOINTS:
        effects[end] = {}
        i = KEYS.index(("meaning", end))
        for other in MODELS[1:]:
            j = KEYS.index((other, end))
            low, high = np.percentile(trials[:, i] - trials[:, j], [2.5, 97.5])
            effects[end][other] = dict(
                delta=float(obs[i] - obs[j]), low=float(low), high=float(high)
            )
    return dict(
        scores=total,
        domains=by,
        paired=effects,
        draws=c.digest(trials.astype("<f8").tobytes()),
        sources_within_domains=sum(map(len, parts)),
        unique_images=len({r["group"] for r in rows}),
    )


def decide(all_rows):
    report = all_rows["sans"]["all"]
    vs = report["paired"]["free"]
    primary = report["scores"]["free"]["meaning"]
    stronger = vs["markov"]["low"] > 0
    assigned = vs["permutation"]["low"] > 0
    practical = (
        primary["precision"] is not None
        and primary["precision"] > 0.5
        and primary["harmful"] is not None
        and primary["harmful"] < 0.05
    )
    return dict(
        relative_to_markov=stronger,
        relative_to_permutation=assigned,
        shape_claim=assigned and stronger,
        precision_and_safety=practical,
        advisory=practical and stronger and assigned,
    )


def main(pin):
    t = s.begin("result")
    cv2.setNumThreads(1)
    q, b = s.load("verified", pin)
    e, el = s.load("enrol", q["enrol"])
    d, dl = s.load("train-data", q["model"])
    b.update(el | dl | s.bindings(s.P / "assess.py"))
    s.check(q["files"], emit.ANSWERS)
    palette = g.Palette.open(c.check(emit.DATA / "atlas.npz", d["files"]["atlas.npz"]))
    x = "reading.jsonl.gz"
    y = "writing.jsonl.gz"
    source = list(c.consume(emit.ORIGINAL / x, e["files"][x]))
    refs = {v["id"]: v for v in c.consume(emit.ORIGINAL / y, e["files"][y])}
    if len(refs) != len(source) or len(source) != e["lemon"]["rows"]:
        raise ValueError("Changed source or target ledger")

    @lru_cache(maxsize=32768)
    def recognise(ch, face):
        return palette.read(g.stamp(ch, face), face)

    predictions = c.consume(
        emit.ANSWERS / "responses.jsonl.gz", q["files"]["responses.jsonl.gz"]
    )
    results = {}
    complete = []
    for face, key in enumerate(emit.STYLES):
        start = perf_counter()
        records = [
            score(next(predictions), item, refs[item["id"]], face, recognise, palette)
            for item in source
        ]
        complete.extend(records)
        results[key] = {}
        for label, take in (
            ("all", records),
            ("nonshort", [r for r in records if r["nonshort"]]),
        ):
            print(key, label, len(take), round(perf_counter() - start, 2), flush=True)
            results[key][label] = bounds(take)
    if next(predictions, None) is not None:
        raise ValueError("Unexpected trailing responses")
    record = c.rows(LEDGER, complete)
    s.finish(
        "result",
        t,
        b,
        verified=pin,
        ledger=record,
        columns=COLUMNS,
        order=KEYS,
        comparisons=results,
        decision=decide(results),
        seed=s.SEED,
        draws=DRAWS,
        styles=emit.STYLES,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
