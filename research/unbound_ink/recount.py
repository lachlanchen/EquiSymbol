"""Independent rank, threshold, clock and cluster recount."""

from collections import defaultdict
from time import perf_counter
import sys

import numpy as np
from research.quote_or_silence.recount import independent_draws, matches, ratio
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write
from . import grade, seal
from .seal import a as study, c, u

PUBLIC = study.ROOT / "recount.json"


def recover(spec):
    data = list(load_rows(study.LEDGER, spec["observations"]))
    assert len(data) == 658
    cuts = {}
    for group in (0, 1):
        hits = [r for r in data if r["group"] == group and r["position"] == r["target"]]
        i = ((len(hits) + 1) * 2) // 25
        for arm in u.COMPONENTS:
            threshold = sorted(r["scores"][arm] for r in hits)[i - 1] if i else None
            assert spec["limits"][arm][group] == threshold
            cuts[group, arm] = threshold
    return cuts


def verify_actions(records, older, release):
    saved = {r["id"]: r for r in load_rows(grade.old.LEDGER, older["ledger"])}
    rows = {r["id"]: r for r in records}
    limits = recover(c.admit(study.PUBLIC, release["bindings"]["scale"]))
    count = 0
    for r in seal.rows(release["records"], "all"):
        ident = r["id"]
        view = r["view"]
        row = rows[ident]
        decisions = row["answers"][view]
        for k, prior in grade.COMPACT.items():
            assert decisions[k] == saved[ident]["answers"][view][prior]
        if r["failure"]:
            for k in u.METHODS:
                assert decisions[k] == dict(
                    accepted=False, exact=False, spelled=False, failure=r["failure"]
                )
        else:
            g = r["group"]
            assert g == row["visual_group"] and decisions["every"]["accepted"]
            for k, score in r["scores"].items():
                t = limits[g, k]
                assert decisions[k]["accepted"] == (t is None or score >= t)
                if k != "concentration":
                    assert decisions["zero_" + k]["accepted"] == (score >= 0.0)
            for k in u.METHODS:
                assert decisions[k] | dict(accepted=True) == decisions["every"]
        count += len(decisions)
    assert count == len(grade.ARMS) * 25078
    return count


def confirm_speed(rows, short, meta, earlier):
    lookup = {r["id"]: r for r in rows}
    observed = seal.rows(meta["release"]["records"], "timed")
    historic = load_rows(grade.old.SPEED, earlier["timings"])
    for r, obs, old in zip(short, observed, historic, strict=True):
        assert r["id"] == obs["id"] == old["id"]
        doc = lookup[r["id"]]
        assert r["absent"] == doc["absent"] and r["page"] == doc["passage"]
        assert r["reader"] == obs["elapsed"] and r["general"] == old["general"]
        for key in old:
            assert old[key] == r[key.replace("reader", "compact")]
        x = doc["answers"]["clean"]["transport"]
        if meta["checked"]["timing_repeated"] == 512:
            assert r["reader_hit"] == (x["spelled"] and x["accepted"])
            assert r["reader_no"] == (x["failure"] is None and not x["accepted"])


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
                    raw[g, 5] += r["answers"][v][
                        "deep" if k in grade.COMPACT else "every"
                    ]["exact"]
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
                errors.append(
                    matches(policies[grade.CANDIDATE][m] - policies[other][m], r)
                )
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
    earlier, _ = grade.previous(report["compact_recount"])
    rows = list(load_rows(grade.LEDGER, report["ledger"]))
    short = list(load_rows(grade.SPEED, report["timings"]))
    decisions = verify_actions(rows, earlier, meta["release"])
    confirm_speed(rows, short, meta, earlier)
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
        compact = data["versus_compact"]
        entry = compact | dict(
            general=compact["compact"],
            reader_minus_general=compact["reader_minus_compact"],
        )
        counter = [
            r
            | dict(
                general=r["compact"],
                general_hit=r["compact_hit"],
                general_no=r["compact_no"],
                capped=False,
            )
            for r in short
        ]
        errors.extend(
            speed(counter, lang, dict(full=entry, uncapped=entry), report["draws"])[:4]
        )
    cost = c.receipt(root, start)
    assert cost["seconds"] < 3600 and cost["swap_bytes"] == 0
    write(
        PUBLIC,
        dict(
            grade=pin,
            code=c.ENGINE(study.HERE / "recount.py", c.HERE / "recount.py"),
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
