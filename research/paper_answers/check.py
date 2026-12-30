"""Independent recount with common-reference maxima and a multinomial block matrix."""

from collections import Counter
import re
import string
import sys
import numpy as np
from research.scientific_reading import papers
from research.printed_lines import grade as previous
from . import study as s, grade
from .study import c


def tokens(t):
    word = "".join(x for x in t.lower() if x not in string.punctuation)
    return re.sub(r"\b(?:an|the|a)\b", " ", word).split()


def target(item):
    a = item["answer"]
    if a.get("unanswerable"):
        return "unanswerable"
    if a.get("yes_no") is not None:
        return "yes" if a["yes_no"] else "no"
    return a.get("free_form_answer") or " ".join(a.get("extractive_spans", []))


def recount(x, targets, refs, actor):
    score = np.zeros(4)
    if x["stop"] not in ("stop", "close") or not (x["text"] or "").strip():
        return score
    a = tokens(x["text"])
    for y, r in zip(targets, refs, strict=True):
        if not y.strip():
            continue
        b = tokens(y)
        shared = sum(min(a.count(t), b.count(t)) for t in set(a))
        same = float(a == b)
        f = 1.0 if not a + b else 2.0 * shared / (len(a) + len(b))
        score[:2] = np.maximum(score[:2], (same, f))
        if actor == x["paper"] and any(k in r["sites"] for k in x["fields"]):
            score[2:] = np.maximum(score[2:], (same, f))
    return score


def main(pin):
    t, b = s.begin(
        "check",
        s.path("result"),
        s.path("seal"),
        s.paper.path("check"),
        s.paper.path("result"),
    )
    result = s.read("result", pin)
    data = grade.authorised(result["seal"])
    past = s.paper.read("result", s.paper.read("check", s.PAPER)["source"])
    old = {r["question"]: r for r in s.paper.rows(past, previous.CREDIT)}
    truth = {
        c.digest(q["question_id"]): list(map(target, q["answers"]))
        for doc in papers.original("dev")[1].values()
        for q in doc["qas"]
    }
    stats = Counter()
    methods = ("several", "one", "images", "other", "root")
    keys = ("exact", "f1", "supported", "supported_f1")
    drift = 0.0
    ledger = list(s.rows(result, grade.LEDGER))
    gates = []
    for g, (group, total) in enumerate(s.SPLITS.items()):
        subset = [i for i, q in enumerate(data) if q["group"] == group]
        ids = [data[i]["id"] for i in subset]
        distinct = list(dict.fromkeys(ids))
        assert len(ids) == total and len(distinct) == 44
        cluster = np.array([[p == k for k in ids] for p in distinct], np.float64)
        counts = np.zeros((10000, 44))
        for j, draw in enumerate(
            np.random.Generator(np.random.PCG64(30270131 + g)).integers(
                44, size=(10000, 44)
            )
        ):
            counts[j] = np.bincount(draw, minlength=44)
        w = counts @ cluster
        sizes = w.sum(1)
        reports = result["groups"][group]
        for mode in ("strict", "anchor"):
            answers = []
            for i in subset:
                q = data[i]
                key = q["question"]
                assert ledger[i]["key"] == key
                d = old[key]["methods"][mode]
                r = d["methods"]["lines"]
                row = [
                    recount(
                        q["responses"][k], truth[key], d["answers"]["lines"], q["id"]
                    )
                    for k in methods[:-1]
                ]
                row.append([r["exact"], r["f1"], r["joint_exact"], r["joint_f1"]])
                table = np.array(
                    [[ledger[i][mode][arm][name] for name in keys] for arm in methods]
                )
                assert np.allclose(row, table, atol=1.0e-14, rtol=0)
                answers.append(row)
                stats["scores"] += len(methods) * len(keys)
            a = np.array(answers)
            for i, k in enumerate(methods):
                for j, name in enumerate(keys):
                    vals = a[:, i, j]
                    expect = vals.mean() if "f1" in name else vals.sum()
                    assert abs(reports[mode]["results"][k][name] - expect) < 1.0e-12
                    if i == 0:
                        continue
                    delta = a[:, 0, j] - vals
                    got = reports[mode]["contrasts"][k][name]
                    low, high = np.percentile((w @ delta) / sizes, [2.5, 97.5])
                    drift = max(
                        drift,
                        float(
                            max(
                                abs(got["ci"][0] - low),
                                abs(got["ci"][1] - high),
                                abs(got["mean"] - delta.mean()),
                            )
                        ),
                    )
                    assert got["gains"] == sum(delta > 0) and got["losses"] == sum(
                        delta < 0
                    )
                    if (
                        g == 0
                        and mode == "anchor"
                        and k in ("one", "other")
                        and name in ("f1", "supported")
                    ):
                        gates.append(low > 0)
                    stats["intervals"] += 1
        for label in ("rank", "route", "kind"):
            for k, r in reports[label].items():

                def group_of(i):
                    if label == "route":
                        return data[i]["responses"]["several"]["route"]
                    return ledger[i][label]

                ix = [i for i in subset if group_of(i) == k]
                assert len(ix) == r["total"]
                for arm in methods:
                    for name in keys:
                        expected = sum(ledger[i]["anchor"][arm][name] for i in ix)
                        if "f1" in name:
                            expected /= len(ix)
                        assert abs(expected - r["results"][arm][name]) < 1.0e-12
                stats["strata"] += 1
    assert (
        len(gates) == 4
        and all(gates) == result["decision"]["qualified"]
        and drift < 1.0e-11
    )
    assert stats["intervals"] == 64 and stats["scores"] == 11880
    s.finish(
        "check",
        t,
        b,
        result=pin,
        counts=dict(stats),
        maximum=drift,
        verified=True,
        qualified=all(gates),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
