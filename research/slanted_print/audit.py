"""Recount success and paired intervals from the saved pictures' readbacks."""

from collections import Counter
from math import isclose
import sys

import numpy as np
import pyarrow.parquet as pq

from research.open_reading import reserve as source, emit as legacy, corpus
from research.receipt_transfer import study as receipt
from . import study as s
from .study import c, old


def check_draw(groups, delta, estimate):
    labels, ids = np.unique(np.asarray(groups), return_inverse=True)
    den = np.bincount(ids)
    numer = np.bincount(ids, weights=delta)
    assert len(labels) == len(den)
    n = len(den)
    boot = np.random.default_rng(s.SEED)
    values = []
    for _ in range(100):
        idx = boot.choice(n, (100, n), replace=True)
        w = np.zeros((100, n))
        np.add.at(w, (np.arange(100)[:, None], idx), 1)
        values.extend(((w @ numer) / (w @ den)).tolist())
    observed = [sum(delta) / len(delta), *np.quantile(values, [0.025, 0.975])]
    assert np.allclose(
        observed, [estimate["mean"], *estimate["ci"]], rtol=0, atol=1e-13
    )
    return observed


def edit_distance(a, b):
    """Levenshtein, one unconstrained unit cost per symbol."""
    if len(b) > len(a):
        a, b = b, a
    if a == b:
        return 0
    if not b:
        return len(a)
    # Python integer bit-vector recurrence. The high bit tracks distance.
    masks = {}
    for j, k in enumerate(b):
        masks[k] = masks.get(k, 0) | (1 << j)
    score = len(b)
    pivot = 1 << (score - 1)
    up, down = -1, 0
    for c1 in a:
        hit = masks.get(c1, 0)
        both = hit | down
        crosses = (((hit & up) + up) ^ up) | hit
        higher = down | ~(crosses | up)
        lower = up & crosses
        score += int(bool(higher & pivot)) - int(bool(lower & pivot))
        higher = (higher << 1) | 1
        up = (lower << 1) | ~(higher | both)
        down = higher & both
    return score


def linguistic(v, lang, options):
    y = corpus.normalized(v.get("answer", ""), lang)
    refs = [corpus.normalized(x, lang) for x in options]
    assert all(refs)

    def tokens(a):
        return Counter(a.split() if lang == "en" else a)

    a = tokens(y)

    def grade(x):
        b = tokens(x)
        overlap = sum(min(v, b.get(k, 0)) for k, v in a.items())
        return 2 * overlap / (a.total() + b.total())

    return int(y in refs), max(map(grade, refs))


def verify_answers(source_set, raw, signed, ratings):
    checks = Counter()
    eligible = {x["pid"] for x in source_set["cases"]}
    articles = old.read("reservation", s.PAGES)
    document = {r["pid"]: r for r in old.rows(articles, source.PANEL)}
    targets = {
        (r["pid"], j): o
        for r in old.rows(articles, source.REFERENCES)
        for j, o in enumerate(r["values"])
    }
    assert len(targets) == 512
    for lang in s.ORIGINS:
        status = {}
        for kind in ("tilted", "upright"):
            recs = ratings["panels"][lang][kind]
            targets_seen = [
                k
                for k in targets
                if document[k[0]]["lang"] == lang
                and (kind == "upright" or k[0] in eligible)
            ]
            groups = [document[k[0]]["group"] for k in targets_seen]
            assert len(groups) == recs["n"] and len(set(groups)) == recs["articles"]
            arm_keys = (
                ("plain", "auto", "companion", "known")
                if kind == "tilted"
                else ("plain", "auto")
            )
            assert set(recs["arms"]) == set(arm_keys)
            predictions = {}
            for arm in arm_keys:
                successes = []
                f1 = []
                abstentions = 0
                both = Counter()
                for p, i in targets_seen:
                    if kind == "tilted":
                        sign = (
                            ("tilted", p, 1 - i, "auto")
                            if arm == "companion"
                            else ("tilted", p, i, arm)
                        )
                    else:
                        sign = ("upright", p, i, arm)
                        if sign not in raw:
                            sign = ("upright", p, i, "plain")
                    v = raw[sign]
                    target = targets[p, i]
                    saved = signed[kind, p, i]["arms"][arm]
                    exact, score = linguistic(v, lang, target["gold"])
                    assert exact == saved["exact"] and isclose(
                        score, saved["f1"], abs_tol=1e-12
                    )
                    successes.append(exact)
                    both[p] += exact
                    f1.append(score)
                    fail = v["status"] != "chosen"
                    assert fail == saved["abstain"] and saved["packet"] == v.get(
                        "packet"
                    )
                    abstentions += fail
                    checks["questions"] += 1
                    if kind == "tilted" and arm != "companion":
                        for field, k, reference in (
                            ("page", "p", document[p]["passage"]),
                            ("question", "q", document[p]["items"][i]["text"]),
                        ):
                            dist = edit_distance(
                                reference, (v[k] or {}).get("text", "")
                            )
                            assert saved[field]["edits"] == dist
                            checks["edits"] += 1
                predictions[arm] = np.asarray(successes)
                expected = recs["arms"][arm]
                assert int(predictions[arm].sum()) == expected["exact"]
                assert sum(x == 2 for x in both.values()) == expected["both"]
                assert isclose(sum(f1) / len(f1), expected["f1"], abs_tol=2e-13)
                assert abstentions == expected["unavailable"]
            for arm, report in recs["paired"].items():
                diff = predictions["auto"] - predictions[arm]
                limits = check_draw(groups, diff, report)
                assert (
                    int((diff > 0).sum()) == report["won"]
                    and int((diff < 0).sum()) == report["lost"]
                )
                status[kind, arm] = limits[1]
                checks["intervals"] += 1
        tilted = ratings["panels"][lang]["tilted"]
        yield (
            (
                tilted["articles"] >= 40
                and tilted["arms"]["auto"]["exact"] * 10 >= 3 * tilted["n"]
                and status["tilted", "plain"] > 0
                and status["tilted", "companion"] > 0
                and status["upright", "plain"] > -0.03
            ),
            dict(checks),
        )


def verify_scans(meta, raw, saved, result):
    assert receipt.read("result", s.CONFIRM)["seal"] == s.SEALED
    assert receipt.read("seal", s.SEALED)["verified"]
    f = pq.read_table(
        receipt.download.corpus("train"), columns=["words"], use_threads=False
    )

    def symbols(text):
        return "".join(filter(str.isalnum, text.lower()))

    costs = []
    groups = []
    counts = []
    assert len(meta) == len(saved) == 51
    for v in meta:
        k = v["ordinal"]
        groups.append(v["vendor"])
        expected = symbols("".join(f.column(0)[k].as_py()))
        counts.append(len(expected))
        y = saved[k]
        assert len(expected) == y["expected"] > 0 and y["group"] == v["vendor"]
        pair = []
        for arm in ("plain", "auto"):
            item = raw["scan", k, 0, arm]
            x = symbols(item.get("answer", ""))
            d = edit_distance(x, expected)
            assert d == y["arms"][arm]["edits"]
            pair.append(d)
        costs.append(pair)
    for k, a in enumerate(("plain", "auto")):
        assert sum(x[k] for x in costs) == result["arms"][a]["edits"]
    delta = (np.array(costs)[:, 0] - np.array(costs)[:, 1]) / np.array(counts)
    assert (
        int(sum(delta > 0)) == result["better"]
        and int(sum(delta < 0)) == result["worse"]
    )
    return check_draw(groups, delta, result)[1] > 0


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        c.check(s.path("score"), pin),
        receipt.R / "study.py",
        old.R / "corpus.py",
    )
    results = s.read("score", pin)
    assert results["draws"] == 10_000 and results["seed"] == s.SEED
    proof = s.read("verification", results["verification"])
    outputs = s.read("outputs", proof["outputs"])
    s.file(outputs, "layers.zip")
    base = old.read("outputs", s.OLD_OUTPUT)
    old.file(base, legacy.INK)
    roster = s.read("reservation", proof["reservation"])
    raw = {
        ("upright", r["pid"], r["side"], "plain"): r
        for r in old.rows(base, legacy.LOG)
        if r["arm"] == "print"
    }
    for x in s.rows(outputs, "readings.jsonl.gz"):
        raw[
            x["category"], x.get("pid", x.get("ordinal")), x.get("side", 0), x["arm"]
        ] = x
    assert len(raw) == 512 + outputs["total"]
    signed = {}
    scans = {}
    for d in s.rows(results, "scores.jsonl.gz"):
        if d["kind"] == "scan":
            scans[d["ordinal"]] = d
        else:
            signed[d["kind"], d["pid"], d["side"]] = d
    assert len(signed) == 512 + 2 * len(roster["cases"])
    toggles = []
    for decision, counts in verify_answers(roster, raw, signed, results):
        toggles.append(decision)
    natural = verify_scans(roster["vendors"], raw, scans, results["receipts"])
    expected = dict(optional=all(toggles), natural_gain=bool(natural))
    assert expected == results["decision"] and len(toggles) == 2
    counts.update(vendor_edits=2 * len(scans), intervals=counts["intervals"] + 1)
    print(expected, counts, flush=True)
    s.finish("audit", t, b, score=pin, checked=counts, decision=expected)


if __name__ == "__main__":
    main(*sys.argv[1:])
