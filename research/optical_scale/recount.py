"""Verify all paired costs independently from integer timings in the ledger."""

from __future__ import annotations
from collections import Counter
import math
import sys
from time import perf_counter
import numpy as np
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt
from . import replay as r

OUT = r.OUT / "recount.json"


def verify(original, rows):
    assert (
        original["unit"] == "article"
        and original["seed"] == 20270129
        and original["replicates"] == 10000
    )
    strata = ("en-news", "en-reviews", "zh-news", "zh-reviews")
    assert tuple(original["strata"]) == strata
    settings = ("reference", "lift")
    phases = ("contract", "selection", "export")
    cells = Counter()
    for x in rows:
        cells[x["collection"], x["view"], x["first"]] += 1
        for name in settings:
            t = x["ns"][name]
            assert 0 < t["contract"] < t["selection"] < t["export"]
        assert all(isinstance(x["same"][field], bool) for field in original["matches"])
        for d in x["drift"].values():
            assert 0 <= d["differences"] <= d["items"] and (d["differences"] == 0) == (
                d["maximum"] == 0
            )
            assert 0 <= d["maximum"] < math.inf
    for k in strata:
        for v in ("sans", "serif"):
            assert all(cells[k, v, m] == 4 for m in settings)
    assert len(rows) == 64
    assert sum(x["positions"] for x in rows) == original["positions"]
    match = {k: sum(x["same"][k] for x in rows) for k in rows[0]["same"]}
    assert match == original["matches"]
    expected = {
        k: dict(
            maximum=max(x["drift"][k]["maximum"] for x in rows),
            **{
                f: sum(x["drift"][k][f] for x in rows) for f in ("items", "differences")
            },
        )
        for k in rows[0]["drift"]
    }
    assert expected == original["drift"]
    assert original["changed_fingerprints"] == sum(
        x["fingerprints"]["reference"] != x["fingerprints"]["lift"] for x in rows
    )

    def pct(a, p):
        i, f = divmod((len(a) - 1) * p, 1000)
        data = sorted(a)
        return data[i] + (data[i + 1] - data[i]) * f / 1000

    def eq(x, y):
        assert abs(x - y) < 1e-9, (x, y)

    for name, section in [
        ("total", original["timings"]),
        *original["by_study"].items(),
    ]:
        take = [x for x in rows if name in ("total", x["collection"] + "/" + x["view"])]
        assert len(take) == section["n"]
        for ph in phases:
            a = section[ph]
            t = []
            for m in settings:
                xs = [x["ns"][m][ph] for x in take]
                eq(pct(xs, 500) / 1e6, a[m]["median_ms"])
                eq(pct(xs, 950) / 1e6, a[m]["p95_ms"])
                eq(sum(xs) / 1e9, a[m]["seconds"])
                t.append(sum(xs))
            eq(t[0] / t[1], a["ratio"])
            eq((t[0] - t[1]) / 1e9, a["saved_s"])
    rand = np.random.default_rng(20270129)
    counts = []
    for _ in strata:
        ids = rand.integers(4, size=(10000, 4))
        counts.extend((ids == a).sum(axis=1) for a in range(4))
    counts = np.stack(counts, axis=1)
    faster = True
    for ph in phases:
        frame = np.array(
            [
                [
                    sum(
                        x["ns"][m][ph]
                        for x in rows
                        if x["collection"] == s and x["article"] == i
                    )
                    for m in settings
                ]
                for s in strata
                for i in range(4)
            ],
            dtype=np.int64,
        )
        earlier, later = (counts @ frame).T
        for k, a in (("ratio", earlier / later), ("saved_s", (earlier - later) / 1e9)):
            lo, hi = pct(a, 25), pct(a, 975)
            x, y = original["intervals"][ph][k]
            eq(x, lo)
            eq(y, hi)
            if ph != "contract" and k == "saved_s" and lo <= 0:
                faster = False
    same = (
        min(match.values()) == 64
        and max(x["maximum"] for x in expected.values()) <= 1e-6
    )
    assert original["decision"] == dict(
        equivalent=same, faster=faster, passed=same and faster
    )
    return dict(
        articles=len(counts.T),
        calls=len(rows) * 2,
        images=len(set(x["page"] for x in rows)),
        intervals=len(phases) * 2,
        decision=original["decision"],
    )


def main(result):
    t = perf_counter()
    root = cpu()
    if not __debug__ or sha(r.RECORD) != result or OUT.exists():
        raise ValueError("Provide the terminal result checksum")
    a = read(r.RECORD)
    b = a["bindings"]
    assert b == r.bindings(b["protocol"], b["proof"])
    rows = list(load_rows(r.LEDGER, a["ledger"]))
    for x, (tag, _, _) in zip(rows, r.selection(), strict=True):
        assert tag.items() <= x.items()
    report = verify(a, rows)
    write(
        OUT,
        dict(result=result, ledger=a["ledger"], **report, resource=receipt(root, t)),
    )
    print("recount", sha(OUT), report)


if __name__ == "__main__":
    main(*sys.argv[1:])
