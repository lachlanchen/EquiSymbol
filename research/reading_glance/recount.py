"""Rebuild the document comparison from the original stopped answers and keys.

A scalar subsequence recurrence and multinomial weights on whole observations
provide separate implementations of the two main numerical calculations.
"""

from collections import Counter
from math import fsum
import sys
import unicodedata

import numpy as np

from research.document_eye import raw
from . import study as g
from .study import c, z


def normal(s):
    return "".join(filter(str.isalnum, unicodedata.normalize("NFKC", s).lower()))


def similarity(a, b):
    row = [0] * (1 + len(b))
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, 1):
            old = row[j]
            row[j] = diagonal + 1 if x == y else max(row[j - 1], old)
            diagonal = old
    return 2 * row[-1] / max(1, len(a) + len(b))


def measures(answer, target):
    text = answer["text"]
    complete = text is not None and answer["stop"] in {"stop", "close"}
    assert complete == answer["valid"]
    sent = text if complete else ""
    a, b = normal(sent), normal(target)
    return similarity(a, b), int(a != "" and a == b), int(sent != "" and sent == target)


def reference(guide):
    source, _, units, _ = g.enrollment(guide)
    index = {v["i"]: v for v in units}
    targets = {}
    for i, key, doc in raw.rows(z.source(source["archive"]), "dev"):
        if i in index:
            u = index[i]
            assert u["row"] == key and u["qid"] == c.digest(doc["id"])
            assert u["index"] not in targets
            targets[u["index"]] = doc["answer"]
    assert len(index) == len(targets) == len(units) == 256
    return targets


def recount(report, rows, targets, clock, ledger):
    n = len(rows)
    assert n == len(ledger) == len(clock) == len(targets) == report["questions"]
    stats = {}
    consensus = []
    exact = []
    for key in g.ARMS:
        values = []
        stops = Counter()
        actions = length = words = 0
        for i, row in enumerate(rows):
            item = row["arms"][key]
            cost = ledger[i]["arms"][key]
            assert i == row["index"] == ledger[i]["index"]
            target = "".join(targets[i])
            assert c.digest(target) == ledger[i]["target"]
            assert len(targets[i]) == ledger[i]["parts"]
            delivered = item["answer"]["text"] or ""
            marks = measures(item["answer"], target)
            assert marks == (cost["lcs"], cost["normalized"], cost["literal"])
            pos = (i + 1) % n if key == "other_p" else i
            assert item["photo"] == clock[pos]["index"] == pos
            assert clock[pos]["photo"] == ledger[pos]["source"] == rows[pos]["source"]
            charged = key in {"guided", "density", "other_p", "other_q"}
            assert charged == (item["bands"] is not None)
            front = clock[pos]["seconds"]["through_readback"] if charged else 0.0
            sec = item["seconds"]["total"] + front
            assert sec == cost["seconds"] and front == cost["front"]
            values.append((*marks, sec))
            stops[item["answer"]["stop"]] += 1
            actions += len(item["answer"]["feedback"])
            length += len(delivered)
            words += len(delivered.split())
            if key == "guided":
                b = row["arms"]["wide"]
                a = item["answer"]
                other = b["answer"]["text"] or ""
                ok = (
                    a["valid"]
                    and b["answer"]["valid"]
                    and bool(normal(other))
                    and item["bands"]["score"] > 0
                    and item["view"] != b["view"]
                )
                consensus.append(bool(ok and normal(delivered) == normal(other)))
                exact.append(bool(ok and delivered == other))
                assert (
                    consensus[-1] == ledger[i]["agree"]
                    and exact[-1] == ledger[i]["same"]
                )
        stats[key] = np.asarray(values)
        s = report["summary"][key]
        assert dict(stops) == s["stops"]
        assert (length, actions, words) == (
            s["characters"],
            s["actions"],
            s["whitespace_words"],
        )
        assert (s["exact_count"], s["literal_count"]) == tuple(
            stats[key][:, 1:3].sum(axis=0)
        )
    err = 0.0
    selected = np.array(consensus, dtype=bool)
    agreement = report["agreement"]
    assert sum(exact) == agreement["identical"]
    for name, mask in [("agree", selected), ("other", ~selected)]:
        assert agreement[name]["n"] == mask.sum()
        for arm in ("guided", "wide"):
            assert agreement[name]["correct"][arm] == stats[arm][mask, 1].sum()
    assert agreement["repeated_errors"] == (1 - stats["guided"][selected, 1]).sum()
    assert report["seed"] == 512061
    draws = np.random.default_rng(512061).integers(n, size=(10000, n))
    counts = np.empty((10000, n), float)
    for i, sample in enumerate(draws):
        counts[i] = np.bincount(sample, minlength=n)
    means = {}
    lower = {}
    for key, table in stats.items():
        means[key] = {}
        for j, m in enumerate(("lcs", "normalized", "literal", "seconds")):
            mean = fsum(table[:, j]) / n
            err = max(err, abs(report["summary"][key][m] - mean))
            means[key][m] = mean
            if key == "guided":
                continue
            difference = stats["guided"][:, j] - table[:, j]
            result = report["pairs"][key][m]
            assert [result[t] for t in ["less", "equal", "more"]] == [
                (difference < 0).sum(),
                (difference == 0).sum(),
                (difference > 0).sum(),
            ]
            resampled = counts @ difference / n
            bounds = np.quantile(resampled, [0.025, 0.975])
            lower[key, m] = bounds[0]
            err = max(
                err,
                float(np.max(abs(result["interval"] - bounds))),
                abs(result["delta"] - fsum(difference) / n),
            )
    assert err < 1e-10
    test = report["decision"]
    primary = {
        k: bool(lower[k, "lcs"] > 0) for k in ("whole", "density", "other_q", "other_p")
    }
    primary["complete"] = means["guided"]["normalized"] >= means["whole"]["normalized"]
    saved = {m: bool(lower["wide", m] > -0.02) for m in ("lcs", "normalized")}
    saved["faster"] = means["guided"]["seconds"] < means["wide"]["seconds"]
    assert test["primary"] == primary and test["efficiency"] == saved
    assert test["improved"] == all(primary.values()) and test["efficient"] == all(
        saved.values()
    )
    return dict(
        questions=n,
        answers=len(stats) * n,
        intervals=len(lower),
        max_residual=err,
        shared=int(sum(selected)),
        decision=test,
    )


def main(pin):
    tick, bound = g.start(
        "recount",
        g.R / "recount.py",
        g.path("result"),
        g.path("generate"),
        g.path("seal"),
        z.path("service-cuda"),
    )
    report = g.read("result", pin)
    closure = g.read("seal", report["seal"])
    records = g.read("generate", closure["generation"])
    runtime = z.read("service-cuda", report["service"])
    assert closure["verified"] and closure["files"] == records["files"]
    assert report["guide"] == runtime["seal"] == records["guide"] == closure["guide"]
    assert runtime["n"] == report["questions"] == 256
    g.private(closure, g.INK)
    rows = list(c.consume(g.W / g.ANSWERS, records["files"][g.ANSWERS]))
    ledger = list(
        c.consume(g.W / "grades.jsonl.gz", report["files"]["grades.jsonl.gz"])
    )
    clock = list(z.lines(runtime, "service-cuda.gz"))
    targets = reference(report["guide"])
    result = recount(report, rows, targets, clock, ledger)
    print("recount", result, flush=True)
    g.publish("recount", tick, bound, verified=True, result=pin, **result)


if __name__ == "__main__":
    main(*sys.argv[1:])
