"""Recompute the paired answer and evidence contrasts from the ink readbacks."""

from collections import Counter
import math
import re
import string
import numpy as np
from . import study as s, grade as g, seal


def words(x):
    return re.sub(
        r"\b(an|the|a)\b",
        " ",
        x.lower().translate(str.maketrans("", "", string.punctuation)),
    ).split()


def metrics(a, facts, paper):
    ok = a["stop"] in ("stop", "close") and bool(a["text"] and a["text"].strip())
    assert ok == a["valid"]
    h = set(a["fields"]) if a["paper"] == paper else set()
    candidates = [(0, 0.0, 0, 0.0)]
    if ok:
        v = words(a["text"])
        for f in facts:
            if f["target"].strip():
                t = words(f["target"])
                exact = int(t == v)
                matched = sum(min(Counter(t)[k], n) for k, n in Counter(v).items())
                score = 2 * matched / (len(t) + len(v)) if t and v else float(exact)
                accept = any(q in h for q in f["sites"])
                candidates.append((exact, score, exact * accept, score * accept))
    return tuple(map(max, zip(*candidates)))


def recount(rows, draws, seed, limits, papers):
    groups = np.array([r["article"] for r in rows])
    total = np.bincount(groups, minlength=papers)
    vector = np.array(
        [[x["outcomes"][m][k] for m in g.METHODS for k in g.STATS] for x in rows],
        dtype=np.float64,
    )
    count = np.stack(
        [np.bincount(groups, weights=v, minlength=papers) for v in vector.T], axis=1
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    observed = []
    for j in range(0, draws, 256):
        n = min(256, draws - j)
        indices = rng.integers(0, papers, (n, papers))
        w = np.bincount(
            (indices + np.arange(n)[:, None] * papers).reshape(-1), minlength=papers * n
        ).reshape(n, papers)
        observed.append((w @ count) / (w @ total)[:, None])
    a = np.concatenate(observed).reshape(draws, len(g.METHODS), len(g.STATS))
    delta = 0.0
    for name, x in limits.items():
        one, two = map(g.METHODS.index, name.split("-"))
        for z, what in enumerate(g.STATS):
            u = a[:, one, z] - a[:, two, z]
            estimate = np.quantile(u, [0.025, 0.975], method="linear")
            baseline = vector[:, 4 * one + z] - vector[:, 4 * two + z]
            recorded = x[what]
            assert int((baseline > 0).sum()) == recorded["gains"]
            assert int((baseline < 0).sum()) == recorded["losses"]
            delta = max(
                delta,
                abs(baseline.mean() - recorded["delta"]),
                max(abs(estimate - recorded["ci"])),
            )
    assert delta < 1.0e-12
    return delta


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "verify.py",
        s.R / "grade.py",
        s.path("result"),
        s.path("seal"),
        "tests/test_excerpt_scores.py",
    )
    d = s.read("result", pin)
    archive, _, _, previous = g.inputs(d["seal"])
    records = list(s.rows(d, g.SCORES))
    actual = s.rows(archive, seal.ROWS)
    assert len(records) == s.QUESTIONS
    calls = 0
    for row, answer, (info, targets) in zip(
        records, actual, g.references(), strict=True
    ):
        assert info == (row["article"], row["turn"], row["document"], row["question"])
        assert answer["serial"] == row["index"]
        for name in s.ARMS:
            a = answer["replies"][name]
            r = row["outcomes"][name]
            check = metrics(a, targets, answer["paper"])
            assert check == tuple(r[key] for key in g.STATS)
            calls += 1
    assert calls == len(s.ARMS) * s.QUESTIONS
    cases = d["summary"]["all"]["methods"]
    assert (
        cases["root"]["counts"]["exact"] == 82
        and cases["root"]["counts"]["supported"] == 36
    )
    assert previous["decision"]["short_replies"]
    for key, record in cases.items():
        for metric, z in record["counts"].items():
            n = math.fsum(x["outcomes"][key][metric] for x in records)
            assert n == z and n / s.QUESTIONS == record["means"][metric]
    assert d["draws"] == 10000 and d["seed"] == 30270110
    diff = recount(records, d["draws"], d["seed"], d["contrasts"], s.SIZE)
    yes = d["contrasts"]
    eligible = (
        cases["several"]["counts"]["valid"] >= 0.95 * s.QUESTIONS
        and yes["several-single"]["f1"]["delta"] >= 0
        and all(
            yes["several-" + arm][metric]["ci"][0] > 0
            for arm, metric in (
                ("root", "f1"),
                ("root", "supported_f1"),
                ("other", "f1"),
            )
        )
    )
    assert eligible == d["decision"]["application"]
    disk = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
    assert disk < 10 << 30
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        decision=d["decision"],
        calls=calls,
        papers=s.SIZE,
        questions=s.QUESTIONS,
        contrasts=len(yes) * 4,
        deviation=diff,
        study_bytes=disk,
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
