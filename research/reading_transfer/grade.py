"""Score both language interventions after all replies and measured replays have closed."""

from __future__ import annotations

import sys
from time import perf_counter

from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write
from research.visual_reading import grade as first
from . import archives, emit, replay, stats

OUT = archives.PUBLIC / "result.json"
LEDGER = archives.PRIVATE / "grades.jsonl.gz"
CODE = tuple(
    sorted(
        set(
            (
                *first.CODE,
                *emit.CODE,
                "research/reading_transfer/stats.py",
                "research/reading_transfer/grade.py",
                "research/reading_transfer/replay.py",
            )
        )
    )
)


def timing(records, arm, previous):
    # Retain the complete original cost panel, replacing only the Joint calls.
    complete = [dict(scores={**item["systems"][stats.BASE], **item["systems"][arm]}) for item in records]
    prices = first.timing(complete)
    assert all(v == previous["timing"][k] for k, v in prices.items() if not k.startswith("joint-"))
    return {k: v for k, v in prices.items() if not k.startswith("local-")}


def main(pin):
    t = perf_counter()
    root = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve every grade")
    code = {p: sha(p) for p in CODE}
    release, meta, previous, data = replay.inspect(pin)
    assert len(data) == 512 and len({r["id"] for r in data}) == 512
    scores = stats.bootstrap(data)
    decisions = stats.decide(scores)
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
    print("graded", decisions, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
