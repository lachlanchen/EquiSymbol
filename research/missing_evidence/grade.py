"""Score both language interventions after all replies and measured replays have closed."""

from __future__ import annotations

import sys
from time import perf_counter

from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.visual_reading import grade as first
from research.reading_transfer import grade as previous_grade, emit as previous_emit
from research.reading_transfer.grade import timing
from . import train, emit, replay, stats

OUT = train.PUBLIC / "result.json"
LEDGER = train.PRIVATE / "grades.jsonl.gz"
CODE = tuple(
    sorted(
        set(
            (
                *first.CODE,
                *previous_grade.CODE,
                *emit.CODE,
                "research/missing_evidence/stats.py",
                "research/missing_evidence/grade.py",
                "research/missing_evidence/replay.py",
            )
        )
    )
)


def merge_prior(data, earlier):
    if len(data) != len(earlier):
        raise ValueError("Earlier comparison lost questions")
    for current, old in zip(data, earlier, strict=True):
        new = current["systems"]
        if (
            any(current[f] != old[f] for f in ("id", "key", "overlap"))
            or old["systems"][stats.BASE] != new[stats.BASE]
            or set(old["systems"]) != set(stats.CONTROLS)
            or set(new) != {stats.BASE, *stats.ARMS}
        ):
            raise ValueError("Input or reference mismatch")
        for arm in stats.PREVIOUS:
            new[arm] = old["systems"][arm]
    return data


def prior(pin):
    if sha(previous_grade.OUT) != pin:
        raise ValueError("Missing original result")
    record = read(previous_grade.OUT)
    previous_emit.closed(record["answers"])
    return record["decision"]["preferred"], list(load_rows(previous_grade.LEDGER, record["ledger"]))


def main(pin, previous_digest):
    t = perf_counter()
    root = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve every grade")
    code = {p: sha(p) for p in CODE}
    release, meta, previous, data = replay.inspect(pin)
    assert len(data) == 512 and len({r["id"] for r in data}) == 512
    earlier_name, earlier = prior(previous_digest)
    data = merge_prior(data, earlier)
    scores = stats.bootstrap(data)
    decisions = stats.decide(scores, earlier_name)
    clean = [x for x in data if not x["overlap"]]
    assert len(clean) == 508
    extra = stats.bootstrap(clean)
    prices = {a: timing(data, a, previous) for a in stats.ARMS}
    economy = stats.matched(scores, release, meta, prices)
    assert code == {p: sha(p) for p in CODE}
    stamp = save_rows(LEDGER, data)
    assert list(load_rows(LEDGER, stamp)) == data
    costs = receipt(root, t)
    assert costs["seconds"] < 3600 and not costs["swap_bytes"]
    write(
        OUT,
        dict(
            answers=pin,
            previous=previous_digest,
            ledger=stamp,
            code=code,
            primary=scores,
            decision=decisions,
            timing=prices,
            efficiency=economy,
            without_pretraining_matches=extra,
            seed=stats.SEED,
            draws=stats.REPS,
            cost=costs,
        ),
    )
    print("graded", decisions["reading"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
