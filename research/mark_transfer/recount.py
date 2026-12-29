"""Separate scalar LCS and resampling by multiplicities on complete questions."""

from collections import Counter
from math import fsum
from zipfile import ZipFile
import sys
import numpy as np
from research.document_eye import raw
from research.reading_glance.recount import normal, measures
from . import study as h, grade, write, seal
from .study import c, z


def verify(verified, ledger, items, pages, shorter):
    wanted = {q["i"] for q in items}
    original = {
        i: (row, doc)
        for i, row, doc in raw.rows(z.source(verified["archive"]), "dev")
        if i in wanted
    }
    result = []
    for u, meta, record, alt in zip(items, ledger, pages, shorter, strict=True):
        i = u["index"]
        d, doc = original[u["i"]]
        assert d == u["row"] and u["qid"] == c.digest(doc["id"])
        target = "".join(doc["answer"])
        assert (
            meta["index"] == i
            and meta["source"] == u["sha"]
            and len(normal(target)) == meta["length"]
        )
        assert (
            c.digest(target) == meta["answer"] and len(doc["answer"]) == meta["parts"]
        )
        case = {}
        for name in grade.ARMS:
            prev = name == "ink96"
            arm = record["arms"]["ink" if prev else name]
            a = alt["answer"] if prev else arm["answer"]
            assert a["feedback"] == arm["answer"]["feedback"][: 96 if prev else 256]
            g = meta["arms"][name]
            stats = dict(
                zip(("lcs", "normalized", "literal"), measures(a, target), strict=True)
            )
            stats.update(
                chars=len(a["text"] or ""),
                stop=a["stop"],
                decision_count=len(a["feedback"]),
                valid=int(a["valid"]),
                readable=int(a["text"] is not None),
                cap=int(a["stop"] == "cap"),
            )
            if not prev:
                view = name if name in ("other_p", "other_q") else "same"
                elapsed = record["views"][view]["seconds"]["front"]
                stats.update(
                    front=elapsed,
                    writer=arm["seconds"]["respond"],
                    total=elapsed + arm["through_output_s"],
                    through_output=arm["through_output_s"],
                )
            assert stats == g
            case[name] = stats
        result.append(case)
    return result


def resample(cases, r):
    n = len(cases)
    rng = np.random.default_rng(512082)
    assert n == r["n"] and r["seed"] == 512082
    weights = np.stack(
        [np.bincount(rng.integers(0, n, size=n), minlength=n) for _ in range(10000)]
    ).astype(float)

    def col(arm, name):
        return np.asarray([v[arm][name] for v in cases])

    worst = 0
    for name in grade.ARMS:
        expected = r["summary"][name]
        assert dict(Counter(col(name, "stop"))) == expected["stops"]
        for metric in (
            "decision_count",
            "normalized",
            "literal",
            "cap",
            "valid",
            "readable",
            "chars",
        ):
            assert expected[metric] == int(col(name, metric).sum())
        for metric in ("lcs", *(() if name == "ink96" else grade.TIME)):
            worst = max(worst, abs(fsum(col(name, metric)) / n - expected[metric]))
    wins = {}
    total = 0
    for pair, table in r["intervals"].items():
        a, b = pair.split("-")
        for metric, g in table.items():
            x = col(a, metric) - col(b, metric)
            distribution = sorted((weights @ x) / n)

            def point(q):
                pos = q * 9999
                i = int(pos)
                return distribution[i] + (pos - i) * (
                    distribution[i + 1] - distribution[i]
                )

            ci = [point(0.025), point(0.975)]
            assert g["better"] == np.count_nonzero(x > 0) and g[
                "worse"
            ] == np.count_nonzero(x < 0)
            worst = max(
                worst,
                abs(g["mean"] - fsum(x) / n),
                max(abs(u - v) for u, v in zip(ci, g["interval"], strict=True)),
            )
            if metric == "lcs":
                wins[pair] = ci[0] > 0
            total += 1
    assert worst < 1e-11
    spatial = all(wins["field-" + k] for k in ["off", "moved", "image"])
    both = wins["field-other_q"] and wins["field-other_p"]

    def eligible(name):
        return (
            wins[name + "-ink"]
            and col(name, "normalized").sum() >= col("ink", "normalized").sum()
        )

    f = eligible("field") and both
    i = eligible("image")
    candidate = "field" if spatial and f else ("image" if i else None)
    assert r["decision"] == dict(
        available=candidate, field=f, image=i, spatial=spatial, exchanges=both
    )
    return total, worst


def main(pin):
    t, b = h.start(
        "recount",
        h.R / "grade.py",
        h.R / "seal.py",
        h.R / "write.py",
        h.R / "recount.py",
        h.path("result"),
        h.path("seal"),
        h.path("write"),
        "research/reading_glance/recount.py",
    )
    outcome = h.read("result", pin)
    closed = h.read("seal", outcome["seal"])
    production = h.read("write", closed["write"])
    assert closed["verified"] and production["files"] == closed["replies"]
    roster, items = h.sources(closed["reservation"])
    records = []
    for item in items:
        key = write.name(item["index"])
        with ZipFile(h.file(production, key)) as archive:
            r = c.orjson.loads(archive.read("request.json"))
            assert (
                r["index"] == item["index"]
                and r["source"] == item["sha"]
                and set(r["arms"]) == set(h.ARMS)
            )
            for k, a in r["arms"].items():
                for path, digest in a["files"].items():
                    assert c.digest(archive.read(k + "/" + path)) == digest
            records.append(r)
    rows = verify(
        roster,
        list(h.rows(outcome, grade.SCORES)),
        items,
        records,
        list(h.rows(closed, seal.SHORT)),
    )
    n, err = resample(rows, outcome)
    h.publish(
        "recount",
        t,
        b,
        result=pin,
        verified=True,
        intervals=n,
        drift=float(err),
        cases=len(items),
        originals=len(items) * 7,
        marks=len(items) * 8,
        decision=outcome["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
