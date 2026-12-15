"""Alternate the raw and two-print readers on the same 64 pages. Start with real cells."""

from collections import defaultdict
from base64 import b64decode
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from research import paired_ink_grade as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import save_rows
from research.stream_legend import read, sha, write

collect = grade.collect
source = grade.source
CLOCK = source.PUBLIC / "clock.json"
CASES = source.PRIVATE / "times.gz"


def grab(archive, rows):
    sample = defaultdict(list)
    for r, (m, q, p) in zip(rows, source.reopen(archive["inputs"]["sources"]), strict=True):
        lang = m["language"]
        assert m["ordinal"] == r["ordinal"]
        if m["view"] == "across" and m["panel"] == "current" and len(sample[lang]) < 32:
            assert m["corpus"] == "mlqa"
            sample[lang].append((r, q, p))
    assert {k: len(v) for k, v in sample.items()} == {"en": 32, "zh": 32}
    return sample


def times(model, sample):
    modes = ["raw", "centre"]
    for trial in range(5):
        for name in modes if trial % 2 == 0 else modes[::-1]:
            for lang in sorted(sample):
                for row, q, p in sample[lang]:
                    start = perf_counter()
                    answer = model.select(q, p, name)
                    elapsed = perf_counter() - start
                    old = row["returns"][name]
                    assert (answer.start, answer.stop) == (old["left"], old["right"])
                    assert answer.pictures == p.take(range(answer.start, answer.stop))
                    assert answer.pictures.fingerprint == old["ink"]
                    assert answer.coordinate == b64decode(old["factors"], validate=True)
                    assert abs(answer.probability - old["confidence"]) < 1e-12
                    yield dict(
                        ordinal=row["ordinal"], language=lang, trial=trial, mode=name, ms=1000 * elapsed
                    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if CLOCK.exists() or CASES.exists():
        raise FileExistsError(CLOCK)
    assert __debug__ and pin and sha(grade.RESULT) == pin
    doc = read(grade.RESULT)
    archive, rows = grade.verified(doc["freeze"], doc["audit"])
    sample = grab(archive, rows)
    t = perf_counter()
    reader = collect.optical.Reader.load(path=collect.SHELL)
    restore = perf_counter() - t
    measurements = list(times(reader, sample))
    assert len(measurements) == 640
    trace = save_rows(CASES, measurements)
    results = {}
    for lang in ("en", "zh", "both"):
        stats = {}
        for mode in ("raw", "centre"):
            panels = [
                [
                    v["ms"]
                    for v in measurements
                    if v["mode"] == mode
                    and v["trial"] == t
                    and (v["language"] == lang or lang == "both")
                ]
                for t in range(1, 5)
            ]
            a = np.array(panels)
            assert a.shape == (4, 64 if lang == "both" else 32) and np.all(a > 0)
            stats[mode] = dict(
                n=int(a.size),
                ms_by_round=a.sum(1).tolist(),
                mean_ms=float(a.mean()),
                p50_ms=float(np.median(a)),
                p95_ms=float(np.percentile(a, 95)),
            )
        results[lang] = dict(times=stats, relative=stats["centre"]["mean_ms"] / stats["raw"]["mean_ms"])
    write(
        CLOCK,
        dict(
            code=sha(Path(__file__)),
            result=pin,
            trace=trace,
            checks=len(measurements),
            parameters=dict(reader=collect.optical.cpu.PARAMETERS, together=archive["parameters"]),
            assets=archive["assets"],
            container_bytes=collect.SHELL.stat().st_size,
            restore_s=restore,
            results=results,
            cost=receipt(cg, start),
        ),
    )
    print(sha(CLOCK), results["both"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("need result sha256")
    main(sys.argv[1])
