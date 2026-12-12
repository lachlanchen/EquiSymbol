"""Close material scores before computing changes, photos and strips separately."""

from collections import Counter
import sys
from time import perf_counter
from research.train_stream_series_gate import (
    load,
    strips,
    groups,
    verify,
    sha,
    write,
    source,
    cpu,
    receipt,
    PUBLIC,
    WORK,
    RUBBING,
    DETAIL,
    signature,
)
from research.emit_stream_rubbing_gate import PANELS, subjects, bindings
from research.stream_exam_kit import save_rows

FREEZE = PUBLIC / "freeze.json"
SCORES = WORK / "decisions.jsonl.gz"


def binding():
    return {**bindings(), "program": sha("research/emit_stream_series_gate.py")}


def run(pin):
    start = perf_counter()
    cg = cpu()
    gate, meta = load(pin)
    if not meta["eligible"] or SCORES.exists() or FREEZE.exists():
        raise ValueError("ineligible or existing predictions")
    training = verify(DETAIL, meta["train"])
    seen = {r["signature"] for r in training}
    omitted = Counter()
    counts = Counter()
    available = {}

    def answer(panel, role, key, pic, inputs=()):
        sig = signature(pic)
        if panel == "additional" and sig in seen:
            omitted[role] += 1
            return
        seen.add(sig)
        t = perf_counter()
        s = gate.score(pic)
        elapsed = perf_counter() - t
        yield dict(
            panel=panel,
            role=role,
            key=key,
            ordinal=counts[panel],
            signature=sig,
            score=s,
            seconds=elapsed,
            decision=s >= gate.minimum,
            inputs=inputs,
        )
        counts[panel] += 1

    def all_rows():
        for panel, role, key, pic in subjects(source(RUBBING)):
            yield from answer(panel, role, key, pic)
            if counts[panel] == PANELS[panel]:
                print(panel, counts[panel], round(perf_counter() - start, 3), flush=True)
        if counts != PANELS:
            raise ValueError(counts)
        skip = {h for _, r in groups("test") for h in r["inputs"]}
        for family, seq, pic in strips("test", 401997, skip, available):
            if skip.intersection(seq):
                raise ValueError("reused test glyph")
            yield from answer("additional", family, signature(pic), pic, seq)

    payload = save_rows(SCORES, all_rows())
    write(
        FREEZE,
        dict(
            code=binding(),
            fit=pin,
            counts=counts,
            skipped=omitted,
            available=available,
            rows=payload,
            cost=receipt(cg, start),
        ),
    )
    print(sha(FREEZE), counts)


if __name__ == "__main__":
    run(*sys.argv[1:])
