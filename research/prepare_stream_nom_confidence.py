"""Reconstruct mark-level development calibration with no access to evaluation records."""

from dataclasses import asdict
import sys
import time

import numpy as np

from research import emit_stream_nom_adaptation as prev
from research.emit_stream_nom_adaptation import fixed, corpus, cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import read, write, sha

PLAN = "ed4f320b068d3fcd024f7bb5aa2cbe2c39bdbf6232df25a5616873d462d4bcd8"
PUBLIC = prev.PUBLIC / "confidence"
PRIVATE = prev.PRIVATE / "confidence"
DEV = PUBLIC / "material.json"
DATA = PRIVATE / "calibration.jsonl.gz"


def prepare(dev):
    then = time.perf_counter()
    group = cpu()
    if not __debug__ or sha(PUBLIC / "design.md") != PLAN or DEV.exists() or DATA.exists():
        raise ValueError("check calibration status")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    status, alphabet, readers = prev.restore(dev)
    camera = readers["trained"]
    detect, _ = fixed.models()
    pages = []
    n = correct = accepted = 0
    for entry, png, row in corpus.examples(fixed.INVENTORY, "dev", targets=True):
        analysis = detect(corpus.open_page(png))
        marks = analysis.glyphs
        _, gold = fixed.aligned(row["chars"], [asdict(b) for b in analysis.boxes])
        d = camera.predict(marks)
        assert len(marks) == len(gold) and camera.index.read_addresses(d) == d.rows
        pages.append(
            dict(
                page=entry["source"],
                group=entry["group"],
                visual=marks.fingerprint,
                rect=[b.rect for b in analysis.boxes],
                rows=list(d.rows),
                first=list(d.cosines),
                margin=list(d.leads),
                mask=list(d.accepted),
                gold=gold,
            )
        )
        n += len(marks)
        correct += sum(alphabet[j] == g for j, g in zip(d.rows, gold, strict=True))
        accepted += sum(d.accepted)
    assert (
        len(pages) == 25
        and status["crops"] == n == 5426
        and correct == status["chosen"]["matched"] == 3661
    )
    assert accepted == sum(v["n"] for v in status["chosen"]["cutoffs"])
    verify = read(prev.train.FIT)["bindings"]["projection"]
    assert sha(prev.data.CHOICE) == verify
    with np.load(prev.data.SAMPLES, allow_pickle=False) as z:
        counts = np.bincount(z["label"], minlength=len(alphabet))
        assert int(counts.sum()) == 24753
    write(
        DEV,
        dict(
            design=PLAN,
            script=sha("research/prepare_stream_nom_confidence.py"),
            validation=dev,
            pages=len(pages),
            works=len({p["group"] for p in pages}),
            crops=n,
            right=correct,
            shown=accepted,
            source=save_rows(DATA, pages),
            real=sha(prev.data.SAMPLES),
            training=verify,
            cost=receipt(group, then),
        ),
    )
    print(sha(DEV), correct, accepted, flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
