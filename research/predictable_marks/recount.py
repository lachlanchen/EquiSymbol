"""Recount from authenticated replies, publisher answer arrays and group IDs."""

from collections import Counter
from decimal import Decimal
from math import isclose
import re
import sys
import unicodedata

import numpy as np
import pyarrow.parquet as pq

from . import sources as src, seal
from .sources import E, W, R, c


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def decimal(t):
    if not re.fullmatch(r"[-+]?(?:[0-9]+[.]?[0-9]*|[.][0-9]+)%?", t):
        return None
    return Decimal(t.strip("%")).scaleb(-int(t.endswith("%")) * 2)


def correct(row, gold, chart):
    z = row.get("record") or {}
    writing = (z.get("text") or "").strip()
    if not z.get("valid"):
        return False, False
    assert z.get("stop") != "cap"
    if not chart:
        return writing == gold, False
    raw = norm(writing)
    literal = raw in {norm(h) for h in gold}
    n = decimal(raw)
    options = [decimal(norm(h)) for h in gold]
    approx = n is not None and any(
        t is not None and abs(t - n) * 20 <= abs(t) for t in options
    )
    return literal, literal or approx


def inspect_time(measure, rows):
    n = len(rows)
    x = [r for r in rows if r["status"] == "emitted"]
    assert len(x) == measure["status"]["emitted"] and n == measure["count"]
    assert Counter(r["record"]["stop"] for r in x) == measure["stops"]
    assert sum(len(r["record"]["feedback"]) for r in x) == measure["decisions"]
    for key, k in [("kept", "kept"), ("model_positions", "positions")]:
        assert sum(r["view"][key] for r in x) == measure[k]
    assert sum(u for r in x for u in r["view"]["pictures"]) == measure["visual"]
    for key, d in measure["times"].items():
        v = np.array([r[key] for r in x])
        for stat, actual in {
            "median": np.median(v),
            "total": v.sum(),
            "mean": v.mean(),
        }.items():
            assert isclose(actual, d[stat], rel_tol=1.0e-11)


def pairs(hits, groups, reported, supply, seed, count):
    # Rebuild each paired difference directly, with integer counts by cluster.
    labels = list(dict.fromkeys(groups))
    assert len(labels) == reported["groups"]
    index = {k: i for i, k in enumerate(labels)}
    ids = np.array([index[k] for k in groups])
    n = np.bincount(ids)
    v = np.stack([np.bincount(ids, weights=h) for h in hits.values()]).T
    # Replicate frequencies in place of indexing the original hits.
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        weights = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n))
        samples.append((weights @ v) / (weights @ n))
    rates = np.array(samples)
    checks = 0
    for i, (name, a) in enumerate(hits.items()):
        assert reported["grades"][name][supply] == sum(a)
        for j, (other, b) in enumerate(hits.items()):
            if name == other:
                continue
            record = reported["comparisons"][supply][name][other]
            keys = Counter(zip(a, b, strict=True))
            assert (
                record["gain"],
                record["loss"],
                record["both"],
                record["neither"],
            ) == (
                keys[True, False],
                keys[False, True],
                keys[True, True],
                keys[False, False],
            )
            lim = np.percentile(rates[:, i] - rates[:, j], [2.5, 97.5])
            np.testing.assert_allclose(
                [record["mean"], record["lo"], record["hi"]],
                [(sum(a) - sum(b)) / len(a), *lim],
                atol=1.0e-14,
                rtol=0.0,
            )
            checks += 1
    return checks


def recount(pin):
    started = c.start()
    path = E / "result.json"
    rec = c.read(path, pin)
    c.verify(rec["bindings"])
    manifest, panel, arms = seal.authorized(rec["freeze"])
    upstream = src.verified("sources", manifest["source"])
    images = src.source(upstream["bindings"][str(src.ASSET)])
    keys = pq.read_table(
        c.check(images, upstream["table"]), columns=["label"], use_threads=False
    )["label"].to_pylist()
    mixed = src.previous.verified("sources", upstream["mixed"])
    mixed_keys = {
        r["id"]: r["answer"]
        for _, rows in src.previous.subjects(mixed["source"], fields=["id", "answer"])
        for r in rows
    }
    old = list(c.consume(W / "grades.jsonl.gz", rec["ledger"]))
    out = {}
    for name, originals in panel.items():
        chart = name == "charts"
        score = rec["panels"][name]
        ordered = [x for x in old if x["panel"] == name]
        groups = [x["group"] if chart else x["question"] for x in originals]
        assert groups == [r["group"] for r in ordered]
        gold = keys if chart else [mixed_keys[r["id"]] for r in originals]
        yes = {}
        distinct = {}
        for arm, rows in arms[name].items():
            inspect_time(score["costs"][arm], rows)
            yes[arm] = [correct(x, y, chart) for x, y in zip(rows, gold, strict=True)]
            assert len(yes[arm]) == len(originals)
            distinct[arm] = sum(
                (x.get("record") or {}).get("text")
                != (y.get("record") or {}).get("text")
                for x, y in zip(arms[name]["full"], rows, strict=True)
            )
        comparisons = 0
        for j, test in enumerate(("exact", "relaxed") if chart else ("exact",)):
            hits = {k: [z[j] for z in v] for k, v in yes.items()}
            for k, values in hits.items():
                assert values == [x["methods"][k][test] for x in ordered]
            comparisons += pairs(hits, groups, score, test, rec["seed"], rec["draws"])
        out[name] = dict(
            rows=sum(map(len, yes.values())),
            intervals=comparisons,
            changed_text_vs_full=distinct,
            groups=len(set(groups)),
        )
    print(
        "verified",
        c.save(
            E / "recount.json",
            dict(
                source=c.sha(R / "recount.py"),
                result=pin,
                panels=out,
                cost=c.cost(started),
            ),
        ),
        out,
    )


if __name__ == "__main__":
    recount(*sys.argv[1:])
