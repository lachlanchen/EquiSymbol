"""Verify closed gate and detector decisions before counting route admission."""

from collections import Counter
import gzip
import json
from pathlib import Path
import statistics
import sys
import time

from research.emit_stream_material import FREEZE, ROWS, PANELS, bindings
from research.train_stream_material import FIT, LOG, STUDY, STUDY_RESULT
from research.stream_clay_material import PUBLIC
from research.stream_rubbings import verify, cpu, receipt, write, sha

RESULT = PUBLIC / "result.json"


def summarize(group, records, training):
    enrolled = [r for r in records if r["group"] == group]
    rows = [r for r in enrolled if r["image"] not in training]
    new = group in ("new", "ancient", "books", "bone")
    if not new:
        rows = enrolled
    positive = group in ("new", "tablet")
    misses = [r for r in rows if r["route"] != positive]
    return dict(
        n=len(rows),
        omitted=len(enrolled) - len(rows),
        distinct=len(set(r["image"] for r in rows)),
        learning_overlap=sum(r["image"] in training for r in enrolled),
        screened_in=sum(r["accepted"] for r in rows),
        routed=sum(r["route"] for r in rows),
        first_error=misses[0]["ordinal"] if misses else None,
        median_gate_ms=1000 * statistics.median(r["gate_seconds"] for r in enrolled),
        median_total_ms=1000 * statistics.median(r["seconds"] for r in enrolled),
    )


def run(pin):
    cg = cpu()
    start = time.perf_counter()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    study = verify(STUDY / "result.json", STUDY_RESULT)
    freeze = verify(FREEZE, pin)
    meta = verify(FIT, freeze["fit"])
    if freeze["bindings"] != bindings() or sha(ROWS) != freeze["rows"]:
        raise ValueError("new answers")
    training = {r["image"] for r in verify(LOG, meta["log"])}
    with gzip.open(ROWS, "rt") as f:
        rows = [json.loads(line) for line in f]
    counts = Counter()
    for r in rows:
        assert counts[r["group"]] == r["ordinal"]
        counts[r["group"]] += 1
        assert r["accepted"] == (r["score"] >= meta["minimum"])
        assert (r["n"] is None) == (not r["accepted"])
        assert r["route"] == (r["accepted"] and r["n"] >= 4 and r["confident"] >= 3)
    assert counts == freeze["counts"] == PANELS
    report = {g: summarize(g, rows, training) for g in PANELS}
    new_images = {r["image"] for r in rows if r["group"] == "new"}
    other = {r["image"] for r in rows if r["group"] != "new"}
    assert new_images.isdisjoint(other)
    tests = dict(
        development=meta["qualified"],
        localization=study["criteria"]["localization"],
        regression=report["tablet"]["routed"] >= 24
        and not any(report[g]["routed"] for g in ("ayto", "typeset", "strips")),
        additional=report["new"]["distinct"] >= 24
        and report["new"]["routed"] >= 0.8 * report["new"]["n"],
        negatives=all(
            report[g]["n"] > 0 and not report[g]["routed"] for g in ("ancient", "books", "bone")
        ),
    )
    write(
        RESULT,
        dict(
            freeze=pin,
            fit=freeze["fit"],
            original=STUDY_RESULT,
            screen=meta["weights"],
            groups=report,
            checks=tests,
            qualified=all(tests.values()),
            recount=sha(Path(__file__)),
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), tests, [(g, r["n"], r["screened_in"], r["routed"]) for g, r in report.items()])


if __name__ == "__main__":
    run(*sys.argv[1:])
