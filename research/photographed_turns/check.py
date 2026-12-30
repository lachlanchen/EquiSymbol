"""Second calculation from the actual packets, using no official evaluator code."""

import sys
from collections import Counter
import numpy as np
from research.turn_memory import census, check as old
from . import study as s, grade as g, emit as m, reserve
from .study import c


def totals(table, domains, keep, report):
    by = Counter()
    iv = []
    for name in sorted(set(domains)):
        iv.append([i for i, d in enumerate(domains) if name == d])
    tg = np.zeros((len(domains), 6, 2))
    for (i, j), answers in table.items():
        if keep(j):
            by[i] += 1
            tg[i] += answers
    freq = np.array([by[i] for i in range(len(domains))])
    n = int(freq.sum())
    agg = tg.sum(axis=0) / n
    for i, name in enumerate(s.ARMS):
        assert n == report["arms"][name]["n"]
        np.testing.assert_allclose(
            agg[i],
            [report["arms"][name][k] for k in ("f1", "em")],
            rtol=0.0,
            atol=1e-12,
        )
    rng = np.random.default_rng(s.SEED)
    # Work in shorter blocks, preserving domain-major draws and source order.
    v = np.zeros((10000, 6, 2))
    b = np.zeros(10000)
    for ids in iv:
        for j in range(0, 10000, 200):
            sl = slice(j, j + 200)
            ix = rng.choice(ids, size=(200, len(ids)), replace=True)
            v[sl] += tg[ix].sum(1)
            b[sl] += freq[ix].sum(1)
    assert b.min() > 0

    def effects(values):
        a, p, q, b, d, t = values
        return dict(
            passage=((p - a) + (b - q)) * 0.5,
            question=((q - a) + (b - p)) * 0.5,
            joint=b - a,
            interaction=(a - q) + (b - p),
            matched=b - d,
            keyboard_gap=t - b,
            passage_first=p - a,
            question_first=q - a,
        )

    draws = effects((v / b[:, None, None]).transpose(1, 0, 2))
    means = effects(agg)
    assert set(draws) == set(report["contrasts"])
    worst = 0.0
    for k, y in draws.items():
        lo, hi = np.quantile(y, [0.025, 0.975], axis=0)
        for j, name in enumerate(("f1", "em")):
            item = report["contrasts"][k][name]
            drift = np.subtract(
                (lo[j], hi[j], means[k][j]), (*item["ci"], item["delta"])
            )
            worst = max(worst, float(abs(drift).max()))
    assert worst < 1e-11
    return worst


def main(pin):
    start = s.start(
        "check",
        s.R / "check.py",
        s.path("result"),
        s.R / "grade.py",
        "research/turn_memory/check.py",
    )
    res = s.read("result", pin)
    seal = s.read("seal", res["seal"])
    assert (
        seal["verified"]
        and seal["read"] == res["read"]
        and seal["source"] == res["source"]
    )
    log = s.read("read", res["read"])
    rows = reserve.roster(s.read("sources", res["source"]))
    gold = c.read(census.DEV, res["references"])["data"]
    assert len(gold) == len(rows) == 500
    scores = {
        (x["arm"], x["index"], x["turn"]): x
        for x in c.consume(s.W / g.SCORES, res["files"][g.SCORES])
    }
    verified = set()
    diff = 0.0
    arms = {k: i for i, k in enumerate(s.ARMS)}
    for case in c.consume(s.W / m.RECORD, log["files"][m.RECORD]):
        i = case["index"]
        a = gold[i]
        assert a["id"] == rows[i]["id"]
        for j, x in enumerate(case["events"]):
            key = case["arm"], i, j
            assert key not in verified
            verified.add(key)
            rec = scores[key]
            txt = x.get("answer", {}).get("text") or ""
            assert rec["valid"] == bool(txt.strip())
            refs = [
                r[j]["input_text"]
                for r in [a["answers"], *a["additional_answers"].values()]
            ]
            em, f1 = old.scores(refs, txt) if txt.strip() else (0, 0)
            diff = max(diff, abs(rec["em"] - em), abs(rec["f1"] - f1))
    assert verified == set(scores) and diff < 1e-12
    drifts = []
    for key in s.GROUPS:
        stories = [r for r in rows if r["group"] == key]
        domains = [r["domain"] for r in stories]
        v = {}
        for i, r in enumerate(stories):
            for j in range(len(r["pictures"])):
                seq = [scores[arm, r["index"], j] for arm in arms]
                v[i, j] = np.array([[e["f1"], e["em"]] for e in seq])
        for k, keep in (
            ("first", lambda t: t == 0),
            ("later", lambda t: t > 0),
            ("all", lambda t: True),
        ):
            drifts.append(totals(v, domains, keep, res["groups"][key][k]))
    base = seal["stats"]["regions"]
    group = res["groups"]["remaining"]
    x = group["later"]["contrasts"]
    valid = group["all"]["arms"]["lines"]
    ok = (
        not base["text_drift"]
        and not base["status_drift"]
        and valid["valid"] * 20 >= 19 * valid["n"]
        and min(x[cx]["f1"]["ci"][0] for cx in ("matched", "joint")) > 0
    )
    assert ok == res["decision"]["application"]
    s.finish(
        "check",
        start,
        result=pin,
        verified=True,
        application=ok,
        requests=len(scores),
        max_score_difference=diff,
        max_interval_difference=max(drifts),
        intervals=6 * 8 * 2,
        line=log["line_weights"],
        reader=log["reader"],
    )
    print("Application", ok, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
