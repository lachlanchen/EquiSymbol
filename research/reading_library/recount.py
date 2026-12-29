"""Reconstruct source selection and writing scores from the frozen responses."""

from math import fsum
import sys
import unicodedata
import numpy as np
from research.document_eye import grade as original
from . import study as b, gate, grade, write
from .study import c


def norm(s):
    return "".join(v for v in unicodedata.normalize("NFKC", s).lower() if v.isalnum())


def similarity(a, b):
    d = [0] * (len(b) + 1)
    for x in a:
        prior = d
        d = [0]
        for j, y in enumerate(b):
            d.append(prior[j] + 1 if x == y else max(d[-1], prior[j + 1]))
    return 2 * d[-1] / max(1, len(a) + len(b))


def check(estimates, totals, fields):
    errors = []
    for key, arms in estimates.items():
        expected = totals[key]
        for name in fields:
            x = fsum(arms[name])
            if name == "lcs":
                x /= len(arms[name])
            errors.append(abs(expected[name] - x))
    return max(errors)


def paired(n, observed, estimates):
    rng = np.random.default_rng(512063)
    weight = np.stack(
        [np.bincount(draw, minlength=n) for draw in rng.choice(n, (10000, n))]
    )
    differences = []
    total = 0
    for label, comparisons in observed.items():
        left, right = label.split("-")
        for key, test in comparisons.items():
            changes = np.asarray(estimates[left][key], float) - np.asarray(
                estimates[right][key], float
            )
            assert (
                int(sum(changes > 0)) == test["gain"]
                and int(sum(changes < 0)) == test["loss"]
            )
            actual = [
                fsum(changes) / n,
                *np.quantile(weight @ changes / n, [0.025, 0.975]),
            ]
            differences.extend(
                abs(a - t)
                for a, t in zip(actual, [test["change"], *test["limits"]], strict=True)
            )
            total += 1
    return total, max(differences)


def main(pin):
    tick, bound = b.start(
        "recount",
        b.R / "recount.py",
        b.R / "gate.py",
        b.path("gate"),
        b.path("result"),
        b.path("retrieval"),
        b.R / "grade.py",
    )
    scores = b.read("result", pin)
    closed = b.read("gate", scores["gate"])
    rank = b.read("retrieval", scores["rank"])
    saved, _, _, roster, units, ranks, data = gate.records(closed["write"])
    assert closed["seal"] == rank["seal"] == saved["seal"]
    truth = original.truth(roster, units[: write.K])
    checks = list(b.rows(scores, grade.CHECKS))
    fields = ("joint", "normalized", "literal", "lcs", "page", "seconds")
    all_values = {k: {m: [] for m in fields} for k in write.ARMS}
    for i, (scored, case) in enumerate(zip(checks, data, strict=True)):
        key = "".join(truth[i]["answer"])
        correct_page = units[i]["page"]
        assert c.digest(key) == scored["target"] and i == scored["index"]
        for arm in write.ARMS:
            required = (
                correct_page
                if arm in ("guided", "wide")
                else (
                    units[i + 1]["page"] if arm == "other_p" else int(ranks[arm][i, 0])
                )
            )
            issued = case["physical"][case["arms"][arm]]
            assert issued["page"] == required
            record = issued["record"]["answer"]
            assert record["valid"] == (
                record["stop"] in ("stop", "close") and record["text"] is not None
            )
            reply = record["text"] if record["valid"] else ""
            exact = int(bool(norm(reply)) and norm(reply) == norm(key))
            row = scored["arms"][arm]
            assert row["answer"] == c.digest(reply)
            values = dict(
                literal=int(bool(reply) and reply == key),
                normalized=exact,
                joint=int(required == correct_page) * exact,
                page=int(required == correct_page),
                lcs=similarity(norm(reply), norm(key)),
                seconds=row["seconds"],
            )
            for m, value in values.items():
                assert value == row[m]
                all_values[arm][m].append(value)
    error = check(all_values, scores["summary"], fields)
    total, drift = paired(write.K, scores["comparisons"], all_values)
    combined = {}
    for k, batch in ranks.items():
        places = [
            answers.tolist().index(r["page"]) + 1
            for answers, r in zip(batch, units, strict=True)
        ]
        combined[k] = {
            "top" + str(m): [int(x <= m) for x in places] for m in (1, 5, 10)
        }
        for name, indicator in combined[k].items():
            assert sum(indicator) == rank["totals"][k][name]
        combined[k]["rr"] = [1 / p for p in places]
        assert (
            abs(fsum(combined[k]["rr"]) / len(places) - rank["totals"][k]["rr"]) < 1e-12
        )
    n, diff = paired(
        len(units), {"full-" + k: v for k, v in rank["paired"].items()}, combined
    )
    top = max(error, drift, diff)
    assert top < 1e-8 and total + n == 54
    b.publish(
        "recount",
        tick,
        bound,
        result=pin,
        verified=True,
        rankings=len(units) * len(ranks),
        responses=write.K * len(write.ARMS),
        paired=total + n,
        drift=top,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
