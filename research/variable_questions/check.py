"""Reconstruct grades directly from the sealed output strips and integer labels."""

from collections import Counter, defaultdict
from decimal import Decimal
from zipfile import ZipFile
import sys
import numpy as np
from research.reading_quantities.check import verify_output
from . import grade, emit, study as s
from .study import c


def interval(groups, x, y, report):
    cluster = defaultdict(list)
    for key, a, b in zip(groups, x, y, strict=True):
        cluster[key].append(a - b)
    rng = np.random.default_rng(s.SEED)
    ix = rng.choice(len(cluster), (10000, len(cluster)))
    n = np.array(list(map(len, cluster.values())))
    u = np.array(list(map(sum, cluster.values())))
    draws = u[ix].sum(1) / n[ix].sum(1)
    ci = np.percentile(draws, [2.5, 97.5])
    diff = np.subtract(x, y)
    assert np.allclose(ci, report["ci"], atol=1e-12, rtol=0)
    assert report["groups"] == len(n) and report["n"] == n.sum()
    assert report["gains"] == (diff > 0).sum() and report["losses"] == (diff < 0).sum()
    assert abs(diff.mean() - report["delta"]) < 1e-12


def target(i, keys):
    return format((Decimal(keys[i]["label"][-1]) / 1000000).normalize(), "f")


def check(result, packet, panel):
    labels = list(s.rows(panel, "labels.gz"))
    singles = Counter()
    decisions = defaultdict(list)
    grouped = defaultdict(list)
    pairs = Counter()
    questions = defaultdict(dict)
    for raw, obs in zip(
        s.rows(packet, emit.emit.LOG), s.rows(result, "outcomes.gz"), strict=True
    ):
        assert all(
            raw[k] == obs[k] for k in ("id", "group", "view", "mate", "i", "corpus")
        )
        i = raw["i"]
        mode = raw["view"]
        if raw["corpus"] == "math":
            grouped[mode].append(raw["group"])
        for k in s.ALL:
            answer = raw.get("parts", {}).get(k, {}).get("response")
            if raw["corpus"] == "math":
                scores = verify_output(answer, labels[i]["label"])
                for metric, v in zip(("exact", "supported"), scores, strict=True):
                    assert v == obs["fields"][k][metric]
                    singles[mode, k, metric] += v
                    decisions[mode, k, metric].append(v)
            else:
                text = answer["output"]["text"] if answer else None
                questions[mode, k][i] = (raw["mate"], raw["group"], text)
                assert obs["fields"][k]["hit"] == int(text == target(i, labels))
                assert obs["fields"][k]["swapped"] == int(
                    text == target(raw["mate"], labels)
                )
    tests = 0
    for metric in ("exact", "supported"):
        for mode in ("typed", "pictured", "moved"):
            for k in s.ALL:
                assert singles[mode, k, metric] == result["transfer"][mode][k][metric]
        for name, comparison in result["comparisons"].items():
            a, b = name.split("-")
            x = decisions["pictured", a, metric]
            y = (
                decisions["moved", a, metric]
                if b == "moved"
                else decisions["pictured", b, metric]
            )
            interval(grouped["pictured"], x, y, comparison[metric])
            tests += 1
    for mode in ("typed", "pictured"):
        checks = result["two_questions"][mode]
        by = defaultdict(list)
        for k in s.ALL:
            z = questions[mode, k]
            for i, (j, group, x) in z.items():
                if j < i:
                    continue
                other, key, y = z[j]
                assert other == i and key == group
                p, q = target(i, labels), target(j, labels)
                assert p != q
                both = int(x == p and y == q)
                reverse = int(x == q and y == p)
                pairs[mode, k, "both"] += both
                pairs[mode, k, "moved"] += reverse
                pairs[mode, k, "hits"] += int(x == p) + int(y == q)
                by[k].append(both)
                by[k, "swap"].append(reverse)
            for v in ("both", "moved", "hits"):
                assert pairs[mode, k, v] == checks["all"][k][v]
        for name, report in checks["comparisons"].items():
            a, b = name.split("-")
            interval(
                range(len(by[a])),
                by[a],
                by[a, "swap"] if b == "moved" else by[b],
                report,
            )
            tests += 1
    assert tests == 24
    if not panel["qualification"]:
        assert result["decision"]["qualified_reader"] is None
    return dict(
        intervals=tests,
        answers=packet["outputs"],
        pairs=panel["coverage"]["switch"]["selected"],
    )


def main(pin):
    t, b = s.begin("check", s.path("result"))
    result = s.read("result", pin)
    packet, panel, _, _ = grade.open_data(result["freeze"])
    proof = check(result, packet, panel)
    with ZipFile(s.file(packet, emit.emit.INK)) as bank:
        assert all(c.digest(bank.read(k)) == k for k in bank.namelist())
        stored = len(bank.namelist())
    s.finish("check", t, b, result=pin, verified=True, stored=stored, **proof)


if __name__ == "__main__":
    main(*sys.argv[1:])
