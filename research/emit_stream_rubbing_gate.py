"""Whole material score on each original, with no target coordinate access."""

from collections import Counter
import sys
from time import perf_counter

from research.train_stream_rubbing_gate import load, OUT, TEMP, RUBBING
from research.emit_stream_rubbing_camera import controls
from research.train_stream_material import signature
from research.emit_stream_material import cases
from research.stream_exam_kit import save_rows
from research.stream_rubbings import cpu, receipt, source, images, write, sha

FREEZE = OUT / "freeze.json"
SCORES = TEMP / "scores.jsonl.gz"
PANELS = dict(heji=985, huadong=164, control=723, transfer=1217)


def bindings():
    return {
        k: sha("research/" + k + ".py")
        for k in (
            "emit_stream_rubbing_gate",
            "emit_stream_material",
            "emit_stream_rubbing_camera",
            "prepare_stream_book_script",
            "stream_series",
            "stream_pages",
            "stream_exam_kit",
            "stream_clay_material",
        )
    }


def subjects(info):
    for group in ("heji", "huadong"):
        for r, im in images(info, group):
            yield group, group, r["raw"], im
    for row, im in controls():
        yield "control", row["kind"], row["key"], im
    for group, key, im in cases(info):
        if group == "bone":
            return
        if group != "tablet":
            yield "transfer", group, key, im


def run(pin):
    start = perf_counter()
    group = cpu()
    gate, summary = load(pin)
    if any(f.exists() for f in (FREEZE, SCORES)) or not summary["eligible"]:
        raise ValueError("existing scores or unsuitable calibration")
    counts = Counter()

    def answer():
        for panel, role, key, im in subjects(source(RUBBING)):
            sig = signature(im)
            t = perf_counter()
            score = gate.score(im)
            seconds = perf_counter() - t
            yield dict(
                panel=panel,
                role=role,
                key=key,
                ordinal=counts[panel],
                signature=sig,
                score=score,
                seconds=seconds,
                decision=score >= gate.minimum,
            )
            counts[panel] += 1
            if counts[panel] == PANELS[panel]:
                print(panel, counts[panel], round(perf_counter() - start, 2), flush=True)

    digest = save_rows(SCORES, answer())
    if counts != PANELS:
        raise ValueError(counts)
    write(FREEZE, dict(fit=pin, rows=digest, counts=counts, code=bindings(), cost=receipt(group, start)))
    print(sha(FREEZE))


if __name__ == "__main__":
    run(*sys.argv[1:])
