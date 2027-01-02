"""One answer per request and condition, sealed before any consultation of test labels."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys

from equisymbol.marked_paragraphs import measure as m
from . import capture, observe, fit, study as s
from .study import c


OUT = "choices.jsonl.gz"
VIEWS = "answers.zip"


def emit(row, features, views, writers, output, counts, elapsed):
    if row["role"] not in s.VIEWS:
        raise ValueError("Expected a marked page")
    result = dict(n=row["n"], role=row["role"], source=row["png"], arms={})
    if "source" in row:
        paired = capture.get(views, row["source"])
        assert len(paired) == row["fields"]
    for k in m.ALL:
        given = []
        for j, observed in enumerate(features):
            counts[k]["requests"] += 1
            if observed is None:
                given.append(dict(status=row["status"], stop="abstain", reply=None))
                counts[k]["abstain"] += 1
                continue
            started = perf_counter()
            # The trained head sees the current question alone.
            logits = (
                observed.scores.astype("float64")
                if k == "local"
                else writers[k].scores(observed)
            )
            answer = m.choice(logits)
            elapsed[k] += perf_counter() - started
            p = answer["index"]
            a = row["positions"][p]
            packet = m.return_glyph(paired, row["positions"], p)
            assert row["boxes"][p] == capture.block(
                row["cuts"][a], paired.original.cells[a]
            )
            key = capture.save(output, packet)
            given.append(
                dict(
                    answer,
                    status="selected",
                    stop="one",
                    reply=key,
                    position=a,
                    question=row["asked"][j],
                    source=row["source"],
                    box=row["boxes"][p],
                )
            )
            counts[k]["returned"] += 1
            counts[k]["ties"] += int(answer["margin"] == 0.0)
        result["arms"][k] = given
    return result


def main(pin):
    t, b = s.begin(
        "freeze",
        s.R / "freeze.py",
        s.R / "fit.py",
        s.R / "observe.py",
        s.R / "capture.py",
        c.check(s.path("fit"), pin),
    )
    learned = s.read("fit", pin)
    before = s.read("observe", learned["observation"])
    assert before["capture"] == learned["capture"]
    pictures = s.read("capture", before["capture"])
    writers = {k: fit.restore(learned, k) for k in m.FITTED}
    totals = {k: Counter() for k in m.ALL}
    seconds = Counter()
    records = []

    def write(f):
        with ZipFile(f, "w") as output, ZipFile(
            s.file(pictures, capture.BOOK)
        ) as views:
            for row, samples in observe.read(before):
                if row["role"] in s.VIEWS:
                    assert row["targets"] is None
                    records.append(
                        emit(row, samples, views, writers, output, totals, seconds)
                    )

    files = {VIEWS: c.install(s.W / VIEWS, write), OUT: c.rows(s.W / OUT, records)}
    assert [(r["n"], r["role"]) for r in records] == [
        (i, m) for i in range(594) for m in s.VIEWS
    ]
    assert all(
        t["requests"] == 2376 == t["returned"] + t["abstain"] for t in totals.values()
    )
    print(totals, flush=True)
    s.finish(
        "freeze",
        t,
        b,
        fit=pin,
        capture=learned["capture"],
        observed=learned["observation"],
        files=files,
        records=len(records),
        queries=2376,
        elapsed=seconds,
        totals=totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
