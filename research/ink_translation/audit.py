"""Recompute the two overlap conventions and all paired differences from private outputs."""

from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
import sys
import re
import unicodedata

import numpy as np
import orjson

from . import study as s, ballot, read, emit, reserve, locate, grade, verify
from .study import c


def compact(x):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", x))


def overlap(a, b):
    x, y = compact(a), compact(b)
    p = []
    q = []
    f = []
    for n in range(1, 7):
        m = len(x) - n + 1
        k = len(y) - n + 1
        if min(m, k) < 1:
            break
        seen = defaultdict(int)
        for i in range(m):
            seen[x[i : i + n]] += 1
        z = 0
        for i in range(k):
            g = y[i : i + n]
            if seen[g] > 0:
                seen[g] -= 1
                z += 1
        if z:
            p.append(z / m)
            q.append(z / k)
            f.append(5 / (4 / q[-1] + 1 / p[-1]))
        else:
            p.append(0.0)
            q.append(0.0)
            f.append(0.0)
    total = len(p)
    return (
        sum(f) / max(1, total),
        5 / (4 * total / sum(q) + total / sum(p)) if sum(q) > 0 else 0.0,
    )


def pct(draws, level):
    x = sorted(draws)
    i, r = divmod((len(x) - 1) * level, 1000)
    return x[i] * (1000 - r) / 1000 + x[i + 1] * r / 1000


def close(vals, reference):
    if isinstance(vals, dict):
        assert vals.keys() == reference.keys()
        return max((close(v, reference[k]) for k, v in vals.items()), default=0.0)
    if isinstance(vals, list):
        return max(
            (close(x, y) for x, y in zip(vals, reference, strict=True)), default=0.0
        )
    if isinstance(vals, float):
        err = abs(vals - reference)
        assert err < 5e-12, (vals, reference)
        return err
    assert vals == reference, (vals, reference)
    return 0.0


def summary(cases):
    m = len(cases)
    stats = {k: {} for k in s.SYSTEMS}
    for method in s.SYSTEMS:
        for key in cases[0]["methods"][method]:
            records = [r["methods"][method][key] for r in cases]
            selected = [v for r, v in zip(cases, records, strict=True) if r["digits"]]
            marks = [v["grade"] for v in records if v["grade"] is not None]
            one = {k: sum(v[k] for v in records) / m for k in grade.METRICS}
            one.update(
                {
                    k: sum(v[k] for v in records)
                    for k in ("empty", "complete", "emitted", "visible", "exact")
                }
            )
            one.update(
                digits=len(selected),
                numbers=sum(v["digit_runs"] for v in selected),
                read=len(marks),
                whole=sum(v["meaning"] for v in records),
                grades=dict(Counter(marks)),
                stops=dict(Counter(v["stop"] for v in records)),
            )
            stats[method][key] = one
    return dict(
        documents=len(set(v["document"] for v in cases)),
        segments=m,
        score=stats,
        edits=sum(v["edits"] for v in cases),
        characters=sum(v["length"] for v in cases),
    )


def compare(cases):
    groups = [
        list(pages)
        for _, pages in groupby(
            sorted(cases, key=itemgetter("document")), key=itemgetter("document")
        )
    ]
    n = len(groups)
    # Propagate integer bootstrap multiplicities through a document matrix.
    counted = np.zeros((10000, n), np.int32)
    choices = np.random.Generator(np.random.PCG64(30270226)).choice(
        n, size=(10000, n), replace=True
    )
    np.add.at(counted, (np.arange(len(counted))[:, None], choices), 1)
    denominator = counted @ np.asarray(list(map(len, groups)))
    out = {}
    for metric in grade.METRICS:
        measure = {}
        for k in s.SYSTEMS:
            for arm in cases[0]["methods"][k]:
                by_doc = [sum(x["methods"][k][arm][metric] for x in g) for g in groups]
                measure[k, arm] = np.array(by_doc)
        dirty = {}

        def calc(label, x):
            obs = counted @ x / denominator
            dirty[label] = dict(
                mean=float(x.sum() / len(cases)),
                ci=[pct(obs.tolist(), level) for level in (25, 975)],
            )

        for m in s.SYSTEMS:
            calc(m + "_camera", measure[m, "picture"] - measure[m, "typed"])
            for start in ("typed", "picture"):
                name = m + "_" + start
                observed = measure[m, start]
                if m != "original":
                    calc(name + "_baseline", observed - measure["original", start])
                if m == "predict":
                    calc(name + "_write", observed - measure["write", start])
                if (m, "swap_" + start) in measure:
                    calc(name + "_aligned", observed - measure[m, "swap_" + start])
        out[metric] = dirty
    return out


def conditions(panels, metric):
    main, photo = panels["typeset"], panels["screen"]
    data = main["contrasts"][metric]
    eligible = {}
    for arm in ("write", "predict"):
        count = main["segments"]
        p = main["score"][arm]["picture"]
        rule = dict(
            coverage=count >= 256 and main["documents"] >= 50,
            quality=p[metric] >= 0.25,
            stop=p["complete"] * 100 >= count * 95,
            exchange=data[arm + "_picture_aligned"]["ci"][0] > 0.12,
            baseline=data[arm + "_picture_baseline"]["ci"][0] > -0.05,
        )
        other = photo["contrasts"].get(metric, {}).get(arm + "_picture_aligned")
        eligible[arm] = dict(
            checks=rule,
            qualified=all(rule.values()),
            real_coverage=photo["documents"] >= 24,
            real_dependence=bool(other and other["ci"][0] > 0),
        )
    extra = data["predict_picture_write"]["ci"][0] > 0
    order = ["predict", "write"] if extra else ["write", "predict"]
    hits = [m for m in order if eligible[m]["qualified"]]
    return dict(
        eligibility=eligible,
        predictive_gain=extra,
        preferred=hits[0] if hits else None,
        passes_main=bool(hits),
    )


def resolve(meta, results):
    answers = s.read("outputs", meta["outputs"])
    checked = s.read("verification", meta["verification"])
    assessment = s.read("ballot", meta["ballot"])
    assert (
        assessment["verification"] == meta["verification"]
        and checked["outputs"] == meta["outputs"]
    )
    optics = s.read("inputs", answers["inputs"])
    real = s.read("photos", optics["photos"])
    page = s.read("reservation", optics["reservation"])
    digit = re.compile("[0-9]+")

    def numbers(x):
        return digit.findall(unicodedata.normalize("NFKC", x))

    ref = [orjson.loads(x) for x in c.check(s.WIN, s.LABELS).read_bytes().splitlines()]
    outputs = {tuple(z["runs"]): z["answers"] for z in s.rows(answers, emit.OUTPUT)}
    sources = {(x["panel"], x["order"]): x for x in s.rows(optics, read.PACKETS)}
    marks = {v["id"]: v["grade"] for v in s.rows(assessment, ballot.VOTES)}
    cards = {x["id"]: x for x in s.rows(checked, verify.BLIND)}
    joins = {
        (z["panel"], z["order"], z["arm"]): z["id"]
        for z in s.rows(checked, verify.JOIN)
    }
    assert set(marks) == set(cards) == set(joins.values())
    queries = set()
    peak = 0.0
    n = 0
    for loc, root, file in (
        ("typeset", page, reserve.ROWS),
        ("screen", real, locate.CASES),
    ):
        batch = sorted(s.rows(root, file), key=itemgetter("order"))
        for ix, case in enumerate(batch):
            switched = next(
                (v for v in batch[ix:] + batch[:ix] if v["group"] != case["group"]),
                None,
            )
            assert (switched["key"] if switched else None) == case["donor"]
            key = loc, case["order"]
            assert key not in queries
            queries.add(key)
            case_out = results[key]
            image = sources[key]
            example = ref[case["ordinal"]]
            assert (
                case_out["document"] == c.digest(example["document_id"])
                and case_out["domain"] == example["domain"]
            )
            assert case_out["switch"] == (switched["order"] if switched else None)
            src = example["source"]
            gold = example["target"]
            assert case_out["digits"] == (
                numbers(gold) == numbers(src) and bool(numbers(src))
            )
            for view in ("picture", "typed"):
                for swap, alt in ((False, case), (True, switched)):
                    if not alt:
                        continue
                    origin = sources[loc, alt["order"]]
                    route = tuple(origin[view]["runs"])
                    replies = outputs[route] if route else None
                    for m in s.SYSTEMS:
                        submitted = replies[m] if replies else None
                        text = submitted["text"] if submitted else ""
                        reason = submitted["stop"] if submitted else "unavailable"
                        k = (
                            joins.get((*key, m))
                            if not swap and view == "picture"
                            else None
                        )
                        if k:
                            assert (
                                cards[k]["source"] == case["prompt"]
                                and cards[k]["reply"] == text.strip()
                            )
                        grade_ = marks.get(k)
                        one, two = overlap(text, gold)
                        complete = bool(compact(text)) and reason == "eos"
                        independent = dict(
                            order=one,
                            pooled=two,
                            grade=grade_,
                            stop=reason,
                            complete=complete,
                            empty=not compact(text),
                            digit_runs=numbers(text) == numbers(src),
                            emitted=len(submitted["actions"]) if submitted else 0,
                            visible=len(compact(text)),
                            exact=bool(compact(text))
                            and compact(text) == compact(gold),
                            meaning=complete and grade_ == "whole",
                        )
                        arm = ("swap_" if swap else "") + view
                        peak = max(
                            peak, close(independent, case_out["methods"][m][arm])
                        )
                        n += 1
            assert case_out["edits"] == image["picture"]["edits"]
    assert queries == results.keys() == sources.keys()
    return peak, n, len(marks)


def main(pin):
    t, b = s.begin(
        "audit",
        *(
            s.R / (name + ".py")
            for name in (
                "grade",
                "audit",
                "ballot",
                "verify",
                "read",
                "emit",
                "reserve",
                "locate",
            )
        ),
        c.check(s.path("score"), pin),
    )
    d = s.read("score", pin)
    entries = list(s.rows(d, grade.FILES))
    joined = {(x["panel"], x["order"]): x for x in entries}
    assert len(joined) == len(entries)
    drift, count, cards = resolve(d, joined)
    totals = {}
    for panel, obj in d["panels"].items():
        subset = [q for q in entries if q["panel"] == panel]
        if not subset:
            assert not obj["segments"]
            totals[panel] = obj
            continue
        domains = {x["domain"] for x in subset}
        combined = summary(subset)
        combined.update(
            by_domain={
                k: summary([x for x in subset if x["domain"] == k]) for k in domains
            },
            contrasts=compare(subset),
        )
        drift = max(drift, close(combined, obj))
        totals[panel] = combined
    passed = {metric: conditions(totals, metric) for metric in grade.METRICS}
    close(passed, d["gates"])
    n = sum(len(v) for x in totals.values() for v in x["contrasts"].values())
    print(
        dict(
            maximum_error=drift,
            segments=len(entries),
            arms=count,
            intervals=n,
            cards=cards,
        )
    )
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        outputs=d["outputs"],
        gates=passed,
        maximum_error=drift,
        segments=len(entries),
        decisions=count,
        intervals=n,
        cards=cards,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
