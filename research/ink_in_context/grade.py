"""One strict answer requires the right role and the complete original drawing."""

from __future__ import annotations
from collections import defaultdict, Counter
from itertools import combinations
import sys

import numpy as np

from . import compose, produce as run
from .study import E, R, c, receive, publish, admission, SEED

EDIT = ("first", "second")
DOMAINS = (
    ("two", "en"),
    ("two", "zh"),
    ("four", "en"),
    ("four", "zh"),
    ("four", "es"),
    ("four", "de"),
)
DRAWS = 10000
VIEWS = {a: k for k, names in run.HEADS.items() for a in names}
MEASURES = (
    "all",
    "reverse",
    "individual",
    "same",
    "distractor",
    "other",
    "missing",
    "opaque",
    "replaced",
)


def closed(pin, replicas):
    from .replicate import FILE as EXTRA

    """Read the reference file only after checking the whole, joint return."""
    other = receive("replicas", replicas)
    if other["freeze"] != pin or other["totals"]["replies"] != 59400:
        raise ValueError("Require the complete matched comparison")
    c.check(EXTRA, other["rows"])
    seal = receive("freeze", pin)
    returns = receive("returns", seal["returns"])
    src = receive("sources", seal["source"])
    for k in ("source", "fit", "files", "tally"):
        if seal[k] != returns[k]:
            raise ValueError("Wrong seal")
    if seal["tally"]["arms"] != 11880 or set(returns["files"]) != set(run.FILES):
        raise ValueError("Incomplete")
    for k, v in seal["files"].items():
        c.check(run.OUT / k, v)
    out = list(c.consume(run.OUT / run.FILES[0], seal["files"][run.FILES[0]]))
    public = list(c.consume(E / "cases.jsonl.gz", src["cases"]))
    if len(out) != src["n"] or len(public) != len(out):
        raise ValueError("Count mismatch")
    for i, (given, r) in enumerate(zip(public, out, strict=True)):
        if (
            r["i"] != i
            or any(r[k] != given[k] for k in ("key", "source", "style", "lang"))
            or given["images"] != {k: v["source"] for k, v in r["methods"].items()}
        ):
            raise ValueError("Source order changed")
    refs = list(
        c.consume(compose.DEST / "reference.jsonl.gz", src["private"]["reference"])
    )
    if len(out) != len(refs):
        raise ValueError("Missing targets")
    return src, public, out, refs


def align(m, ref):
    """Do not allow partial shapes or correct ink at a different page address."""
    found = []
    for box, answer in zip(m["boxes"], m["candidates"], strict=True):
        hits = [
            i
            for i, t in enumerate(ref)
            if box == t["rect"] and answer["ink"] == t["key"]
        ]
        if len(hits) > 1:
            raise ValueError("Ambiguous occurrence")
        found.append(hits[0] if hits else -1)
    good = [j for j in found if j >= 0]
    if len(set(good)) != len(good):
        raise ValueError("Duplicate crop")
    return found


def reader(ms, hits, arm):
    result = []
    odds = []
    names = []
    for z in EDIT:
        values = []
        for turn in ms[z]["views"][VIEWS[arm]]:
            out = turn["arms"][arm]
            i = out["pick"]
            values.append(None if i is None else hits[z][i])
            odds.append(None if i is None else out["logs"][i])
            names.append(out["opaque"])
            if i is not None and any(
                out[k] != v for k, v in ms[z]["candidates"][i].items()
            ):
                raise ValueError("Wrong candidate address")
        result.append(values)
    pairs = [(a, b) for a, b in result]
    answers = [z for pair in pairs for z in pair]
    positive = [x == i % 2 for i, x in enumerate(answers)]
    reverse = [x == 1 - i % 2 for i, x in enumerate(answers)]
    same = 0
    # Distinct wrong pieces can both receive the role code -1. Compare slot indices.
    for z in EDIT:
        a, b = (t["arms"][arm]["pick"] for t in ms[z]["views"][VIEWS[arm]])
        same += int(a is not None and a == b)
    return dict(
        roles=answers,
        chosen_logp=odds,
        all=all(positive),
        reverse=all(reverse),
        individual=sum(positive),
        same=same,
        distractor=sum(i is not None and i >= 2 for i in answers),
        other=sum(i == -1 for i in answers),
        missing=answers.count(None),
        opaque=sum(names),
        replaced=sum(reverse),
    )


def grade(public, row, reference):
    compose.verify_swap(reference)
    n = 2 if row["source"] == "two" else 4
    if set(reference) != set(EDIT) or any(len(reference[k]) != n for k in EDIT):
        raise ValueError("Different layout")
    m = row["methods"]
    hits = {k: align(m[k], reference[k]) for k in EDIT}
    eyes = [k in hits[z] for z in EDIT for k in range(2)]
    active = [len(hits[k]) for k in EDIT]
    same_centers = m["first"]["centers"] == m["second"]["centers"]
    same_pixels = m["first"]["pixel_ids"]["frame"] == m["second"]["pixel_ids"]["frame"]
    arms = {name: reader(m, hits, name) for name in run.ARMS}
    for fields in arms.values():
        if (
            fields["individual"] > sum(eyes)
            or fields["all"]
            and fields["reverse"]
            or sum(
                fields[k]
                for k in ("individual", "distractor", "replaced", "other", "missing")
            )
            != 4
        ):
            raise ValueError("Illegal result")
    if same_centers and same_pixels:
        for name in run.HEADS["frame"]:
            before, after = [
                [turn["arms"][name]["pick"] for turn in m[k]["views"]["frame"]]
                for k in EDIT
            ]
            # Identical input and positions must give the same choices for a deterministic reader.
            if before != after:
                raise ArithmeticError("Changed decision on identical input")
    found = sum(x >= 0 for values in hits.values() for x in values)
    return dict(
        key=row["key"],
        article=public["article"],
        source=row["source"],
        i=row["i"],
        style=row["style"],
        lang=row["lang"],
        plain_count=len(m["plain"]["boxes"]),
        known=n,
        proposed=active,
        exact=found,
        desired=sum(eyes),
        available=all(eyes),
        full=found == 2 * n,
        unchanged=same_centers and same_pixels,
        same_centers=same_centers,
        same_pixels=same_pixels,
        hits=hits,
        arms=arms,
    )


def collapse(rows):
    q = np.asarray([r["available"] for r in rows], bool)
    fields = {
        a: np.asarray([r["arms"][a]["all"] for r in rows], bool) for a in run.ARMS
    }
    rev = {
        a + "-reverse": np.asarray([r["arms"][a]["reverse"] for r in rows], bool)
        for a in run.ARMS
    }
    x = {**fields, **rev}
    if not all(np.all(~a | q) for a in x.values()):
        raise ValueError("Unavailable wins")
    combos = [*combinations(run.ARMS, 2), *((a, a + "-reverse") for a in run.ARMS)]
    return fields, x, combos


def summarize(rows, panel):
    kind, lang = panel
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["key"] if kind == "two" else row["article"]].append(i)
    ids = np.array(list(groups.values()), dtype=np.int64)
    if ids.shape != (len(groups), 2 if kind == "two" else 1):
        raise ValueError("Broken cluster structure")
    if kind == "two" and any(
        {rows[i]["style"] for i in g} != set(compose.STYLES) for g in ids
    ):
        raise ValueError("Missing typeface")
    fields, x, combos = collapse(rows)
    draw = np.random.Generator(np.random.PCG64(SEED)).integers(
        len(ids), size=(DRAWS, len(ids))
    )

    def interval(d):
        z = d[ids].mean(1)
        low, high = np.quantile(z[draw].mean(1), [0.025, 0.975])
        return dict(mean=float(z.mean()), bounds=[float(low), float(high)])

    comp = {}
    for a, b in combos:
        result = {}
        for name, mask in (("gain", x[a] & ~x[b]), ("loss", x[b] & ~x[a])):
            chosen = np.flatnonzero(mask)
            result[name] = len(chosen)
            result["first_" + name] = (
                None if not len(chosen) else rows[int(chosen[0])]["i"]
            )
        comp[a + "-vs-" + b] = dict(
            **interval(x[a].astype(int) - x[b].astype(int)), **result
        )

    def count(k):
        return sum(r[k] for r in rows)

    stats = {}
    for arm, hit in fields.items():
        data = {k: sum(r["arms"][arm][k] for r in rows) for k in MEASURES}
        data.update(
            both_prints=int(hit[ids].all(1).sum()),
            interval=interval(hit),
            conditional=data["all"] / count("available")
            if count("available")
            else None,
            per_print={
                s: sum(r["arms"][arm]["all"] for r in rows if r["style"] == s)
                for s in sorted({r["style"] for r in rows})
            },
        )
        stats[arm] = data
    return dict(
        source=kind,
        lang=lang,
        units=len(ids),
        cases=len(rows),
        questions=4 * len(rows),
        all_signs=2 * count("known"),
        all_cuts=sum(sum(r["proposed"]) for r in rows),
        false_alarms=sum(r["plain_count"] > 0 for r in rows),
        empty=sum(x == 0 for r in rows for x in r["proposed"]),
        proposed_histogram=dict(
            sorted(Counter(x for r in rows for x in r["proposed"]).items())
        ),
        **{
            k: count(k)
            for k in (
                "available",
                "desired",
                "exact",
                "full",
                "same_centers",
                "same_pixels",
                "unchanged",
                "plain_count",
            )
        },
        arms=stats,
        comparisons=comp,
    )


def decide(groups):
    targets = ("reverse", "transfer", "place", "appearance")
    domains = [k + "-" + lang for k, lang in DOMAINS[:4]]
    gate = {}
    for name in targets:
        other = "predict-reverse" if name == "reverse" else name
        key = "predict-vs-" + other
        gate[name] = all(
            groups[g]["units"] >= 40 and groups[g]["comparisons"][key]["bounds"][0] > 0
            for g in domains
        )
    return dict(
        required=domains, gates=gate, command=gate["reverse"] and gate["transfer"]
    )


def main(pin, replicas):
    clock = admission("result")
    src, public, outputs, targets = closed(pin, replicas)
    rows = [grade(r, o, t) for r, o, t in zip(public, outputs, targets, strict=True)]
    parts = {
        k + "-" + lang: summarize(
            [r for r in rows if (r["source"], r["lang"]) == (k, lang)], (k, lang)
        )
        for k, lang in DOMAINS
    }
    if sum(g["cases"] for g in parts.values()) != len(rows):
        raise ValueError("Coverage")
    for name, g in parts.items():
        print(
            name,
            g["cases"],
            g["available"],
            {h: v["all"] for h, v in g["arms"].items()},
            flush=True,
        )
    record = decide(parts)
    ledger = c.rows(E / "grades.jsonl.gz", rows)
    print(record)
    publish(
        "result",
        dict(
            freeze=pin,
            replicas=replicas,
            groups=parts,
            draws=DRAWS,
            seed=SEED,
            grades=ledger,
            reference=src["private"]["reference"],
            **record,
        ),
        clock,
        E / "freeze.json",
        E / "replicas.json",
        R / "replicate.py",
        E / "grades.jsonl.gz",
        E / "returns.json",
        R / "grade.py",
        R / "compose.py",
        R / "close.py",
        R / "produce.py",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
