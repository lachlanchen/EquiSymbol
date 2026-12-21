"""Recount decisions directly from stored optical outputs and replay all intervals."""

from collections import defaultdict
from math import fsum, log
from time import perf_counter
import sys

import numpy as np

from research.quote_or_silence.recount import independent_draws, matches, ratio
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write
from . import grade, seal
from .fit import c, train
from .seal import f

PUBLIC = f.OUT / "recount.json"


def settings(fit):
    y = c.admit(f.PUBLIC, fit)
    taps = c.read(f.WEIGHT)
    inventory = c.read(c.sources.OUT)
    face = f.Pictures()

    def section(question):
        return int(fsum(taps.get(key, 0.0) for key in face.ids(question)) > 0)

    course = c.base.dataset(c.COURSE)
    sel = set(course["calibration"])
    ix = [
        section(r["question"])
        for i, r in enumerate(c.project.rows("calibration", inventory))
        if i in sel
    ]
    rules = y["cuts"]
    with np.load(train.CAL, allow_pickle=False) as a:
        for h in (0, 1):
            cohort = [i for i, x in enumerate(ix) if x == h and not a["truth"][i]]
            idx = (len(cohort) + 1) * 2 // 25 - 1
            assert idx >= 0
            for k in ("hit", "mass", "product"):

                def score(i):
                    if k == "hit":
                        return float(a["separated"][i])
                    if k == "mass":
                        return float(a["confidence"][i])
                    return float(a["separated_presence"][i]) + log(
                        float(a["confidence"][i])
                    )

                assert sorted(map(score, cohort))[idx] == rules[k][h]
    assert (
        min(rules["hit"]) == rules["common_hit"]
        and min(rules["product"]) == rules["common"]
    )
    return section, rules


def verify_actions(rows, settings):
    ident, rules = settings
    before = seal.old_reader()
    saved = seal.old.rows("compact", before["packages"])
    source = f.source(False)
    lookup = {r["id"]: r for r in rows}
    counts = 0
    for _, _, view, _, _, questions in seal.base.documents(before["bindings"], source):
        for q in questions:
            record = next(saved)
            doc = lookup[q["id"]]
            assert record["id"] == doc["id"] and record["view"] == view
            j = ident(q["question"])
            assert j == doc["visual_group"]
            obs = doc["answers"][view]
            assert set(obs) == set(grade.ARMS)
            if record["failure"]:
                assert all(
                    not a["accepted"] and a["failure"] == record["failure"]
                    for a in obs.values()
                )
            else:
                h, m, z = (
                    record["scores"][k]
                    for k in ("separated", "confidence", "separated_presence")
                )
                u = z + log(m)
                for k, (value, bound) in dict(
                    always=(1, 0),
                    primary=(u, rules["product"][j]),
                    common=(u, rules["common"]),
                    common_hit=(h, rules["common_hit"]),
                    visual=(h, rules["hit"][j]),
                    original=(h, rules["original"]),
                    mass=(m, rules["mass"][j]),
                    confidence=(m, rules["confidence"]),
                    presence=(z, rules["presence"]),
                ).items():
                    assert obs[k]["accepted"] == (value >= bound)
            counts += len(obs)
    assert counts == 25078 * len(grade.ARMS) and next(saved, None) is None
    return counts


def confirm_speed(rows, short, meta):
    lookup = {r["id"]: r for r in rows}
    for r, obs, y in zip(
        short,
        seal.stream(meta["records"], "reader"),
        seal.stream(meta["records"], "general"),
        strict=True,
    ):
        assert r["id"] == obs["id"] == y["id"]
        doc = lookup[r["id"]]
        assert r["absent"] == doc["absent"] and r["page"] == doc["passage"]
        assert r["reader"] == obs["elapsed"] and r["general"] == y["elapsed"]
        x = doc["answers"]["clean"]["primary"]
        if meta["replay"]["transfers"]:
            assert r["reader_hit"] == (x["spelled"] and x["accepted"])
            assert r["reader_no"] == (x["failure"] is None and not x["accepted"])
        raw = y.get("record", {})
        assert r["capped"] == (raw.get("stop") == "cap")
        assert r["general_no"] == bool(
            raw.get("valid") and not y["failure"] and raw["text"].strip() == "?"
        )


def answers_for(records, domain, report, reps):
    if domain == "transfer":
        rows = [r for r in records if r["kind"] == "transfer"]
    else:
        rows = [r for r in records if r["kind"] == "dev" and r["language"] == domain]
    groups, w = independent_draws(
        rows,
        "domain" if domain == "transfer" else None,
        "group",
        grade.SEEDS[domain],
        reps,
    )
    pages = defaultdict(lambda: [[], []])
    for r in rows:
        pages[r["passage"]][r["absent"]].append(r)
    errors = []
    for v, books in report["intervals"].items():
        policies = {}
        for k, ref in books["methods"].items():

            def inspect(r):
                h = r["answers"][v][k]
                issued = h["accepted"]
                if r["absent"]:
                    return not issued and h["failure"] is None
                return issued and h["exact"]

            raw = np.zeros((len(groups), 8))
            for r in rows:
                g = groups[r["group"]]
                h = r["answers"][v][k]
                if r["absent"]:
                    raw[g, 0] += 1
                    raw[g, 1] += inspect(r)
                else:
                    raw[g, 2] += 1
                    raw[g, 3] += inspect(r)
                    raw[g, 4] += h["spelled"] and h["accepted"]
                    raw[g, 5] += r["answers"][v]["always"]["exact"]
            for yes, no in pages.values():
                for y, n in zip(yes, no):
                    g = groups[y["group"]]
                    raw[g, 6] += 1
                    raw[g, 7] += inspect(y) and inspect(n)
            absent, declined, present, correct, spelled, base, attempts, pairs = (
                w @ raw
            ).T
            assert correct[0] == ref["locations"] and spelled[0] == ref["spellings"]
            assert (
                declined[0] == ref["refusals"]
                and pairs[0] == ref["pairs"]
                and attempts[0] == books["pairs"]
            )
            a = ratio(declined, absent)
            b = ratio(correct, present)
            f = ratio(spelled, present)
            metrics = dict(
                location=b,
                spelling=f,
                refused=a,
                utility=(a + b) / 2,
                balanced_spelling=(a + f) / 2,
                retention=ratio(correct, base),
                both=ratio(pairs, attempts),
            )
            for t, x in metrics.items():
                errors.append(matches(x, ref[t]))
            policies[k] = metrics
        for other, table in books["minus"].items():
            for m, r in table.items():
                errors.append(matches(policies["primary"][m] - policies[other][m], r))
        for k, effects in books["factors"].items():
            a, b, d, e = (
                policies[p][k] for p in ("common_hit", "visual", "common", "primary")
            )
            for key, value in dict(
                group_if_product=e - d,
                group_if_hit=b - a,
                product_if_common=d - a,
                product_if_group=e - b,
                interaction=(e - d) - (b - a),
            ).items():
                errors.append(matches(value, effects[key]))
        if domain != "transfer":
            independent = [
                r
                for r in records
                if r["kind"] == "retention" and r["language"] == domain
            ]
            for k in grade.ARMS:
                kept = sum(
                    r["answers"][v][k]["accepted"] and r["answers"][v][k]["exact"]
                    for r in independent
                )
                assert kept == report["retention"]["views"][v][k]["positive"].get(
                    "exact", 0
                )
    return errors


def speed(records, lang, report, reps):
    rows = [
        dict(r, domain=f"{r['panel']}/{r['domain']}")
        for r in records
        if r["language"] == lang
    ]
    groups, w = independent_draws(
        rows,
        "domain",
        "page",
        grade.SEEDS["speed_" + lang],
        reps,
    )
    errors = []
    for panel in ("full", "uncapped"):
        rows2 = [r for r in rows if panel == "full" or not r["capped"]]
        tables = {}
        for model in ("reader", "general"):
            sums = np.zeros((len(groups), 5))
            for r in rows2:
                v = sums[groups[r["page"]]]
                v[0] += r[model]
                v[1 + int(r["absent"])] += 1
                v[3 + int(r["absent"])] += r[model + ("_no" if r["absent"] else "_hit")]
            elapsed, p, n, h, d = (w @ sums).T
            ref = report[panel][model]
            assert (
                h[0] == ref["hits"]
                and d[0] == ref["refusals"]
                and abs(elapsed[0] - ref["seconds"]) < 1e-8
            )
            score = (ratio(h, p) + ratio(d, n)) / 2
            errors.append(matches(score, ref["balanced"]))
            tables[model] = (elapsed, score)
        a, b = tables["reader"]
        u, v = tables["general"]
        errors.append(matches(ratio(u, a), report[panel]["ratio"]))
        errors.append(matches(b - v, report[panel]["reader_minus_general"]))
    return errors


def main(pin):
    start = perf_counter()
    root = c.bounds(8, False)
    if PUBLIC.exists():
        raise FileExistsError(PUBLIC)
    report = c.admit(grade.OUT, pin)
    assert grade.scripts() == report["code"]
    meta = seal.release(report["seal"])
    rows = list(load_rows(grade.LEDGER, report["ledger"]))
    short = list(load_rows(grade.SPEED, report["timings"]))
    decisions = verify_actions(rows, settings(meta["bindings"]["fit"]))
    confirm_speed(rows, short, meta)
    errors = []
    for group, data in report["tasks"].items():
        errors.extend(answers_for(rows, group, data, report["draws"]))
    for lang, data in report["speed"].items():
        for label, pane in (("pooled", None), ("earlier", 0), ("additional", 1)):
            errors.extend(
                speed(
                    [r for r in short if pane is None or r["panel"] == pane],
                    lang,
                    data[label],
                    report["draws"],
                )
            )
    cost = c.receipt(root, start)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        PUBLIC,
        dict(
            grade=pin,
            code=c.ENGINE(f.HERE / "recount.py", c.HERE / "recount.py"),
            requests=len(rows),
            timed=len(short),
            verified_decisions=decisions,
            intervals=len(errors),
            largest_drift=max(errors),
            cost=cost,
        ),
    )
    print(len(errors), max(errors), sha(PUBLIC), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
