"""Independent verification of all per-turn decisions and paired intervals."""

from collections import defaultdict
from math import fsum
import sys

import numpy as np

from research.shared_turns import check as prior
from . import grade as g, study as s, emit as e, seal
from .study import c


def data(result):
    frozen = s.read("seal", result["seal"])
    assert frozen["verified"]
    docs = seal.sources(frozen["runs"])
    records = list(s.rows(result, g.TABLE))
    ledger = {(r["label"], r["panel"], r["i"], r["turn"]): r for r in records}
    assert len(ledger) == len(records) == result["n"]
    pages = prior.s.read("roster", e.ROSTER)
    source = list(prior.s.rows(pages, "requests.gz"))
    labels = {}
    for lang in ("en", "zh"):
        table = {tuple(z["index"]): z for z in source if z["lang"] == lang}
        for case in prior.g.src.q.source(lang, False):
            page = table.get(tuple(case["index"]))
            if not page:
                continue
            assert (
                case["passage"] == page["passage"]
                and case["article"] == page["article"]
            )
            for j, (text, qa) in enumerate(
                zip(page["questions"], case["qas"], strict=True)
            ):
                assert text == prior.g.src.q.horizontal(qa["question"])
                labels[page["i"], j] = qa
    assert len(labels) == 2396
    coqa = c.read(prior.vote.census.DEV, prior.vote.census.d.DEV)["data"]
    count = 0
    high = 0.0
    for arm, doc in docs.items():
        for policy, view in e.plans(arm):
            tag = g.label(arm, policy, view)
            for real in seal.scan(doc, policy, view):
                i, j = real["i"], real["turn"]
                p = view if view in ("coqa", "archive") else real["scope"]
                answer = ledger.pop((tag, p, i, j))
                text = real.get("text") or ""
                allow = not real["failure"] and bool(text.strip())
                route = real.get("route")
                refusal = bool(real.get("reject"))
                assert (
                    answer["usable"],
                    answer["route"],
                    answer["rejected"],
                    answer["display"],
                ) == (allow, route, refusal, real.get("display"))
                if view in ("coqa", "archive"):
                    line = coqa[i]
                    assert answer["domain"] == line["source"] and answer["group"] == i
                    refs = [
                        v[j]["input_text"]
                        for v in [line["answers"], *line["additional_answers"].values()]
                    ]
                    delivered = allow and not (route == "joint" and refusal)
                    assert delivered == answer["delivered"]
                    em, f1 = prior.vote.scores(refs, text) if delivered else (0.0, 0.0)
                else:
                    assert answer["group"] == source[i]["group"]
                    negative, missing, em, f1 = prior.fresh(
                        labels[i, j], p, allow, refusal, text
                    )
                    assert (negative, missing, allow and refusal) == tuple(
                        answer[x] for x in ("negative", "missing", "reject")
                    )
                high = max(
                    high,
                    prior.compare(answer["f1"], f1),
                    prior.compare(answer["em"], em),
                )
                count += 1
    for r in g.baselines():
        assert r == ledger.pop((r["label"], r["panel"], r["i"], r["turn"]))
    assert not ledger
    return records, dict(observed=count, cited=len(records) - count, peak=high)


def draw(reference):
    units = {}
    for r in reference:
        units.setdefault(r["group"], r.get("domain"))
    order = {h: i for i, h in enumerate(units)}
    rng = np.random.default_rng(30270108)
    sub = list(units.values())
    by = prior.g.tm.GROUPS if sub[0] else (None,)
    samples = []
    for k in by:
        ix = [i for i, value in enumerate(sub) if value == k]
        samples.append(rng.integers(0, len(ix), size=(10000, len(ix)), endpoint=False))
        samples[-1] = np.take(ix, samples[-1])
    return order, np.column_stack(samples)


def confirm(records, result):
    grids = defaultdict(lambda: defaultdict(list))
    for record in records:
        grids[record["panel"]][record["label"]].append(record)
    high = 0.0
    for p, sets in grids.items():
        for name, items in sets.items():
            metrics = result["scores"][p][name]
            for key, rows in [
                ("all", items),
                ("first", [v for v in items if v["turn"] == 0]),
                ("later", [v for v in items if v["turn"] > 0]),
            ]:
                high = max(high, prior.compare_slice(metrics[key], rows))
            if "by_source" in metrics:
                for d, v in metrics["by_source"].items():
                    high = max(
                        high,
                        prior.compare_slice(v, [r for r in items if r["domain"] == d]),
                    )
            if name not in ("shared", "tagged", "words"):
                report = result["selection"][p][name]
                right = "motion" if p in ("archive", "coqa") else "joint"
                assert report["correct"] == sum(r["route"] == right for r in items)
                assert report["wrong"] == sum(
                    bool(r["route"]) and r["route"] != right for r in items
                )
                assert report["joint"] + report["motion"] == sum(
                    r["route"] is not None for r in items
                )
    global_values = defaultdict(list)
    average = defaultdict(list)
    n = 0
    for p in g.FIRST:
        by = grids[p]
        by["reference"] = by["motion" if p == "coqa" else "joint"]
        order, chosen = draw(sorted(by["full"], key=g.address))
        size = np.zeros(len(order))
        for r in by["full"]:
            size[order[r["group"]]] += 1
        nrows = size[chosen].sum(axis=1)
        for key, info in result["pairs"][p].items():
            x, y = key.split("-")
            diff = []
            sums = np.zeros(len(order))
            right = {g.address(b): b["f1"] for b in by[y]}
            for left in by[x]:
                v = left["f1"] - right.pop(g.address(left))
                sums[order[left["group"]]] += v
                diff.append(v)
            assert not right and info["n"] == len(diff)
            assert (info["gain"], info["loss"]) == (
                sum(k > 0 for k in diff),
                sum(k < 0 for k in diff),
            )
            reps = sums[chosen].sum(axis=1) / nrows
            point = fsum(diff) / len(diff)
            average[key].append(point)
            global_values[key].append(reps)
            ci = np.quantile(reps, [0.025, 0.975])
            high = max(
                high,
                prior.compare(point, info["delta"]),
                float(np.max(np.abs(ci - info["interval"]))),
            )
            n += 1
    expected = {k for k, v in global_values.items() if len(v) == 3}
    assert set(result["pooled"]) == expected
    for key in expected:
        info = result["pooled"][key]
        ci = np.quantile(sum(global_values[key]) / 3, [0.025, 0.975])
        high = max(
            high,
            prior.compare(fsum(average[key]) / 3, info["delta"]),
            float(np.max(np.abs(ci - info["interval"]))),
        )
        n += 1
    assert high < 1e-10
    return high, n


def rule(r, ratio):
    admitted = []
    positive = []
    concise = ratio <= 0.25
    for arm in ("full", "packed"):
        ok = all(
            r["pooled"][arm + "-" + m]["interval"][0] > 0 for m in ("shared", "tagged")
        )
        test = r["pooled"][arm + "-" + arm + "_displaced"]["interval"][0] > 0
        assert r["decision"]["signal"][arm] == test
        if test:
            positive.append(arm)
        for p in g.FIRST:
            row = r["scores"][p][arm]["all"]
            lower = {k: v["interval"][0] for k, v in r["pairs"][p].items()}
            ok &= (
                row["usable"] / row["n"] >= 0.95
                and row["f1"] > dict(en=0.4, zh=0.55, coqa=0.4)[p]
            )
            concise &= lower["packed-full"] > -0.01
            if p == "coqa":
                ok &= min(lower[arm + "-motion"], lower[arm + "-words"]) > -0.03
            else:
                ok &= (
                    row["groups"] >= 32 and min(row["answers"], row["negatives"]) >= 24
                )
                ok &= (
                    lower[arm + "-joint"] > -0.03
                    and row["recall"] >= 0.4
                    and lower[arm + "-" + arm + "_substitute"] > 0.0
                )
        if ok:
            admitted.append(arm)
    selected = (
        "packed" if concise and "packed" in admitted else next(iter(admitted), None)
    )
    d = r["decision"]
    assert (admitted, concise, selected) == (
        d["eligible"],
        d["compact"],
        d["preferred"],
    )
    return dict(eligible=admitted, signal=positive, compact=concise, preferred=selected)


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.R / "grade.py",
        s.R / "check.py",
        prior.s.R / "check.py",
        prior.vote.s.R / "check.py",
    )
    r = s.read("result", pin)
    assert r["draws"] == 10000 and r["seed"] == 30270108
    records, signatures = data(r)
    high, n = confirm(records, r)
    pack = s.read(
        "pack",
        s.read("read-packed", s.read("seal", r["seal"])["runs"]["packed"])["pack"],
    )
    ratio = (pack["bytes"]["network"] + pack["bytes"]["blocks"]) / pack["bytes"][
        "motion"
    ]
    state = rule(r, ratio)
    print(state, flush=True)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        review=state,
        high=high,
        intervals=n,
        answers=signatures,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
