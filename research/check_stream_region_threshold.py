"""Check the complete loose-floor baseline against its fixed historical operating point."""

import sys
import struct
from collections import Counter
import time
import statistics
from research import grade_stream_regions as grade
from research.emit_stream_regions import trial, method
from research.stream_legend import read, write, sha

FULL = "556bcb3bc89abd08e00424c39cce8b1ec7540032cded417b982d717ccb40ec22"
ADDITION = grade.PUBLIC / "projection.json"
CONTROL = grade.LOCAL / "baseline.jsonl.gz"


def valid(obj, filtered, threshold, differences=None):
    def keys(marks, floor):
        return sorted((tuple(m["box"]), m["probability"]) for m in marks if m["probability"] >= floor)

    inside = keys(filtered["marks"], threshold)
    frozen = keys(obj["marks"], threshold)
    if len(inside) != len(filtered["marks"]) or len(inside) != len(frozen):
        raise ValueError("Different centre counts at configured cutoff")

    def bits(x):
        return int.from_bytes(struct.pack(">f", x), "big")

    for (box, prob), (prev, raw) in zip(inside, frozen, strict=True):
        ulps = abs(bits(prob) - bits(raw))
        if box != prev or ulps > 4 or not threshold <= prob <= 1 or not threshold <= raw <= 1:
            raise ValueError(f"Different operating point {box} {prev} {ulps}")
        if differences is not None:
            differences[ulps] += 1
    return len(obj["marks"]), len(inside)


def main(pin):
    start = time.perf_counter()
    cg = grade.cpu()
    if pin != FULL or ADDITION.exists() or grade.OUT.exists():
        raise ValueError("Expected the original failed scoring stage")
    h, _, _ = grade.authenticate(pin)
    _, joint = grade.language()
    centre = trial(h["fit"])[0]["baseline"]
    bound = h["thresholds"]["baseline"]
    assert centre.threshold == bound == 0.3219170570373535

    class Fixed:
        def candidates(self, pic):
            return centre.candidates(pic, floor=bound)

    rows = []
    differences = Counter()
    total = selected = 0
    for i, ((addr, pic), p) in enumerate(
        zip(
            grade.source("outside", h["book"]),
            grade.load_rows(grade.archive("outside"), h["files"]["outside"]),
            strict=True,
        )
    ):
        if i != p["id"] or any(p[k] != v for k, v in addr.items()):
            raise ValueError("page differs")
        raw = p["arms"]["baseline"]
        grade.carrier(joint, pic, raw, 0.001)
        filtered, elapsed = method(Fixed(), pic, joint)
        m, n = valid(raw, filtered, bound, differences)
        total += m
        selected += n
        grade.carrier(joint, pic, filtered, bound)
        rows.append(dict(**addr, baseline=filtered, elapsed=elapsed))
        if (i + 1) % 60 == 0:
            print(i + 1, total, selected, round(time.perf_counter() - start, 2))
    if (len(rows), total, selected) != (486, 293142, 2343):
        raise ValueError("Counts differ from threshold log")
    write(
        ADDITION,
        dict(
            frozen=pin,
            checked=len(rows),
            score_distance_ulps=differences,
            raw=total,
            selected=selected,
            threshold=bound,
            loose=0.001,
            code=sha(__file__),
            protocol=sha(grade.PUBLIC / "threshold-correction.md"),
            file=grade.save_rows(CONTROL, rows),
            median=[statistics.median(v) for v in zip(*(x["elapsed"] for x in rows))],
            cost=grade.receipt(cg, start),
        ),
    )
    print("projection", sha(ADDITION), read(ADDITION)["cost"])


if __name__ == "__main__":
    main(sys.argv[1])
