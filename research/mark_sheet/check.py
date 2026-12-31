"""Recount each returned file and response against the exact historical records."""

from collections import Counter
import math
from statistics import median
import sys

from . import study as s


def elapsed(rows):
    totals = [x["cumulative"][-1] for x in rows]
    shots = [x["cumulative"][0] for x in rows]
    later = [z - p for p, z in zip(shots, totals)]
    assert all(
        len(x["cumulative"]) == 2 and 0 < x["opened"] < x["cumulative"][0] for x in rows
    )
    assert all(t > 0 and math.isfinite(t) for t in shots + later + totals)
    return dict(
        pages=len(rows),
        first=sum(shots),
        second=sum(later),
        seconds=sum(totals),
        median_first=median(shots),
        median_second=median(later),
        pass_seconds=[
            sum(x["cumulative"][-1] for x in rows if x["trial"] == i) for i in range(2)
        ],
        peak=max(x["stored"] for x in rows),
    )


def tally(rows, prior):
    signals = [a for r in rows for a in r["answers"]]
    assert len(signals) == len(prior)
    compare = [i for i, (a, b) in enumerate(zip(signals, prior)) if a != b]
    files = [
        (k, h == b.get("files", {}).get(k))
        for a, b in zip(signals, prior)
        for k, h in a.get("files", {}).items()
    ]
    return dict(
        questions=len(signals),
        exact=len(signals) - len(compare),
        differences=compare,
        records=sum(r.get("record") == p.get("record") for r, p in zip(signals, prior)),
        file_count=len(files),
        files=sum(match for k, match in files),
        errors=sum("error" in x for x in signals),
        packets=sum(k == "answer.eqg" for k, t in files),
    )


def measure(rows, archive):
    assert len(rows) == 64
    arms = ("original", "lifted", "fresh", "sheet")
    assert Counter(x["model"] for x in rows) == {k: 16 for k in arms}
    idx = [(x["sample"], x["trial"], x["model"]) for x in rows]
    for i in range(8):
        order = arms[i % 4 :] + arms[: i % 4]
        assert idx[8 * i : 8 * (i + 1)] == [
            (i, k, v)
            for k, sequence in enumerate([order, order[::-1]])
            for v in sequence
        ]
    report = {}
    for k in arms:
        samples = [x for x in rows if x["model"] == k]
        expected = []
        for x in samples:
            n = x["sample"]
            j = (n // 2) * 64 + (n % 2) * 4 + 2
            assert x["j"] == 16 + j
            expected += archive[75 + 2 * j : 77 + 2 * j]
        report[k] = {**elapsed(samples), **tally(samples, expected)}
        assert (report[k]["peak"] > 0) == (k == "sheet")
    return report


def full(network, pin):
    record = s.read(network, pin)
    _, ref = s.historical(network, record["original"])
    files = s.rows(record)
    cold, *pages = files[:272]
    assert [p["j"] for p in pages] == list(range(1, 272)) and record["n"] == 272
    assert len(ref["seconds"]) == len(pages)
    for i, r in enumerate(pages):
        assert len(r["cumulative"]) == (5 if i < 15 else 2)
        assert r["cumulative"] == sorted(set(r["cumulative"]))
        assert 0 < r["opened"] < r["cumulative"][0] and math.isfinite(
            r["cumulative"][-1]
        )
    parity = tally(pages, ref["signals"])
    assert parity["exact"] == record["identical"]
    base = dict(
        **parity,
        peak=max(r["stored"] for r in pages),
        cold=cold["answers"] == [ref["first"]],
        unknown=record["unknown"] == ref["unknown"],
        historical=sum(ref["seconds"]),
        fresh=sum(r["cumulative"][-1] for r in pages),
        short=sum(r["cumulative"][-1] for r in pages[:15]),
        long=sum(r["cumulative"][-1] for r in pages[15:]),
        previous=sum(x.get("previous", False) for r in pages for x in r["answers"]),
    )
    assert len(files[272:]) == record["timings"] == (64 if network == "cited" else 0)
    if network == "cited":
        base["timing"] = measure(files[272:], ref["signals"])
    return base


def decide(full):
    paired = full["cited"]["timing"]
    fast = paired["sheet"]
    return dict(
        both=all(
            x["exact"] == x["questions"] == 587 and x["cold"] and x["unknown"]
            for x in full.values()
        ),
        clock_all=all(r["exact"] == 32 and r["errors"] == 0 for r in paired.values()),
        original=fast["seconds"] < paired["original"]["seconds"],
        lifted=fast["seconds"] < paired["lifted"]["seconds"],
        later=fast["second"] < paired["fresh"]["second"],
    )


def main(english, cited):
    pins = dict(english=english, cited=cited)
    t, b = s.begin(
        "result",
        s.R / "check.py",
        s.R / "replay.py",
        s.path("english"),
        s.path("cited"),
    )
    assert s.read("cited", cited)["prior"] == [english]
    rows = {k: full(k, v) for k, v in pins.items()}
    tests = decide(rows)
    s.finish(
        "result",
        t,
        b,
        ledger=pins,
        results=rows,
        checks=tests,
        verified=True,
        qualified=all(tests.values()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
