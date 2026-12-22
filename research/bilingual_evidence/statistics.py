"""Evaluate every issued reading, including scores with no recognisable spelling."""

from collections import Counter
from fractions import Fraction
import numpy as np
from . import access

BOTH = ("hit", "clc")
METRICS = ("hit", "clc", "joint", "strict", "tc", "lc", "iou", "iou_hit")
FIXED = {
    "combined": (
        "map",
        "transferred",
        "distribution",
        "absolute",
        "image",
        "reply",
        "optical",
        "spelling",
        "log_spelling",
    ),
    "optical": ("spelling", "edit", "auxiliary", "optical_exchanged", "map"),
    "recheck": ("combined", "log_spelling", "spelling"),
    "binding": ("combined",),
    "selection": ("combined", "binding"),
    "separation": ("combined", "binding", "selection"),
}
FIELD = {
    "question": (
        "blank",
        "question_foreign",
        "original_combined",
        "original_binding",
        "original_selection",
        "original_separation",
        "map",
    ),
    "answer": ("blank", "answer_foreign", "question"),
    "corrected": (
        "doubled",
        "question",
        "answer",
        "exchanged",
        "exchange_question",
        "original_combined",
        "combined",
    ),
    "combined": (
        "combined_doubled",
        "map",
        "answer",
        "combined_foreign",
        "original_combined",
    ),
    "map": ("blank", "original_combined"),
}


def pairings(which):
    return [
        (a, b)
        for a, others in (FIELD if which == "field" else FIXED).items()
        for b in others
    ]


def values(x):
    return [x[k] for k in METRICS]


def count(values):
    return np.asarray(values, dtype=np.float64)


def rolled(raw, clusters, seed, reps=10000):
    # Sample images as independent units. All of each sampled photograph's
    # questions travel together. A different number may travel in each draw.
    groups = {}
    ix = np.array([groups.setdefault(k, len(groups)) for k in clusters])
    n = len(groups)
    if not n or len(ix) != len(raw):
        raise ValueError("Empty or mismatched sample")
    sizes = np.bincount(ix).astype(np.float64)
    totals = np.zeros((n, raw.shape[1]))
    np.add.at(totals, ix, raw)
    simulate = np.empty((reps, raw.shape[1]))
    random = np.random.Generator(np.random.PCG64(seed))
    for j in range(0, reps, 127):
        size = min(reps - j, 127)
        draws = random.integers(0, n, size=(size, n))
        z = draws + np.arange(size)[:, None] * n
        m = (
            np.bincount(z.ravel(), minlength=size * n)
            .astype(np.float64)
            .reshape(size, n)
        )
        simulate[j : j + size] = (m @ totals) / (m @ sizes)[:, None]
    return np.percentile(simulate, [2.5, 97.5], axis=0)


def contrasts(data, pairs, seed):
    photos = [e["rgb"] for e in data]
    kinds = sorted(set(x for p in pairs for x in p))
    arrays = {k: count([values(x["grade"][k]) for x in data]) for k in kinds}
    all_differences = np.column_stack([arrays[a] - arrays[b] for a, b in pairs])
    lo, hi = rolled(all_differences, photos, seed)
    panel = {}
    for j, (a, b) in enumerate(pairs):
        left = arrays[a]
        right = arrays[b]
        diff = left - right
        result = {}
        for i, measure in enumerate(METRICS):
            pos = j * len(METRICS) + i
            col = diff[:, i]
            wins = int((col > 0).sum())
            losses = int((col < 0).sum())
            changed = len({photos[k] for k in np.flatnonzero(col != 0)})
            result[measure] = dict(
                delta=float(col.mean()),
                wins=wins,
                losses=losses,
                unchanged=len(data) - wins - losses,
                changed_photos=changed,
                low=float(lo[pos]),
                high=float(hi[pos]),
            )
        panel[a + "/" + b] = result
    return panel


def summaries(data, arms):
    report = {}
    for a in arms:
        grades = [r["grade"][a] for r in data]
        avg = count([values(g) for g in grades]).mean(0)
        counts = {
            m: sum(int(g[m]) for g in grades)
            for m in (
                "hit",
                "strict",
                "joint",
                "iou_hit",
                "empty",
                "finished",
                "undefined",
                "equal",
            )
        }
        lost = sum(g["strict"] and not g["hit"] for g in grades)
        mistaken = sum(g["hit"] and not g["strict"] for g in grades)
        report[a] = dict(
            n=len(grades),
            mean=dict(zip(METRICS, avg.tolist(), strict=True)),
            counts=counts,
            stop=dict(Counter(x["stop"] for x in grades)),
            right_spelling_wrong_place=lost,
            right_place_wrong_spelling=mistaken,
        )
    return report


def strata(data, arms, field):
    subsets = {
        k: [j for j, row in enumerate(data) if row["supporting"][k]]
        for k in ("spelling", "optical", "auxiliary")
    }
    subsets["common"] = [
        j for j, row in enumerate(data) if all(row["supporting"].values())
    ]
    subsets["exchanged_ink"] = [
        j for j, row in enumerate(data) if row["visible"] and row["donor_visible"]
    ]
    subsets["covered_question"] = [j for j, row in enumerate(data) if row["printable"]]
    subsets["exposure"] = [j for j, row in enumerate(data) if any(row["seen"])]
    subsets["known_photo"] = [
        j
        for j, row in enumerate(data)
        if any(not k.endswith(("_questions", "_both")) for k in row["seen"])
    ]
    counts = {k: len(points) for k, points in subsets.items()}
    selected = (
        ("blank", "question", "answer", "corrected", "combined", "original_combined")
        if field
        else (
            "optical",
            "auxiliary",
            "edit",
            "spelling",
            "map",
            "combined",
            "log_spelling",
            "recheck",
        )
    )
    extra = {}
    for name in ("common", "spelling", "known_photo", "exchanged_ink"):
        which = set(subsets[name])
        for tag, select in ((name, True), ("without_" + name, False)):
            take = [row for j, row in enumerate(data) if (j in which) == select]
            extra[tag] = dict(
                n=len(take),
                photos=len({r["rgb"] for r in take}),
                means={
                    k: dict(
                        zip(
                            METRICS,
                            count([values(r["grade"][k]) for r in take])
                            .mean(0)
                            .tolist(),
                            strict=True,
                        )
                    )
                    for k in selected
                }
                if take
                else {},
            )
    return dict(
        n=len(data),
        available=counts,
        absent={k: len(data) - v for k, v in counts.items()},
        descriptives=extra,
    )


def stable(data):
    result = {}
    for arm, other in (("corrected", "doubled"), ("combined", "combined_doubled")):
        ok = [r for r in data if r["proof"][arm]]
        margins = [
            float(
                Fraction(
                    int(r["proof"][arm]["numerator"]),
                    int(r["proof"][arm]["denominator"]),
                )
            )
            for r in ok
        ]
        ok_hits = sum(r["grade"][arm]["hit"] for r in ok)
        left = [r for r in data if not r["proof"][arm]]
        changes = sum(r["moves"][arm]["site"] for r in data)
        printed = sum(r["moves"][arm]["crop"] for r in data)
        result[arm] = dict(
            n=len(data),
            stable=len(ok),
            hits=ok_hits,
            misses=len(ok) - ok_hits,
            unstable=len(left),
            unstable_hits=sum(r["grade"][arm]["hit"] for r in left),
            changed_site=changes,
            changed_crop=printed,
            other=other,
            min_radius=min(margins, default=None),
            radius_percentiles=np.percentile(margins, [5, 25, 50, 75, 95]).tolist()
            if margins
            else [],
        )
    return result


def compare(data, which, language):
    _, arms, seed = access.config(which)
    seed += access.LANGUAGES.index(language)
    d = [r for r in data if language == "all" or r["language"] == language]
    return dict(
        n=len(d),
        photos=len({x["rgb"] for x in d}),
        seed=seed,
        draws=10000,
        totals=summaries(d, arms),
        contrasts=contrasts(d, pairings(which), seed),
        strata=strata(d, arms, which == "field"),
        certificates=stable(d) if which == "field" else None,
    )


def gates(tables, sizes, which):
    def test(lang, a, others, measures=BOTH, margin=None):
        conditions = [
            tables[lang]["contrasts"][a + "/" + b][k]["low"]
            for k in measures
            for b in others
        ]
        return min(conditions) > 0 if margin is None else min(conditions) >= margin

    result = {}
    for lang in ("en", "zh"):
        if which == "field":
            part = dict(
                corrected=test(lang, "corrected", ["doubled"]),
                combined=test(lang, "combined", ["combined_doubled"]),
                both_cues=test(lang, "corrected", ["question", "answer", "exchanged"]),
                adopt=test(
                    lang, "combined", ["original_combined", "map", "combined_foreign"]
                ),
                independent=(
                    sizes["question"] * 100 <= sizes["writer"]
                    and test(lang, "question", ["blank", "question_foreign"], ["hit"])
                    and test(lang, "question", ["original_combined"], ["hit"], -0.03)
                ),
            )
        else:
            part = dict(
                transfer=test(lang, "combined", ["map", "distribution", "transferred"]),
                optical=test(lang, "optical", ["auxiliary", "edit", "spelling"]),
            )
            for arm, n in sizes["frozen_small"].items():
                part[arm] = n * 100 <= sizes["original"] and test(
                    lang, arm, ["combined"], margin=-0.03
                )
        result[lang] = part
    result["both"] = {k: bool(v and result["en"][k]) for k, v in result["zh"].items()}
    return result
