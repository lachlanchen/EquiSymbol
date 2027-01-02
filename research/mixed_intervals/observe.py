"""Record the mixed reader over every training run, with and without each question."""

from time import perf_counter
import sys
import numpy as np
import torch
from research.mixed_quotes import write, study as prior
from equisymbol.mixed_intervals import sight
from . import study as s, course
from .study import c

CODE = [*write.CODE, *course.CODE, s.R / "observe.py"]
BANK = "runs.bin"
ROWS = "index.gz"


def batches(jobs):
    queue = []
    for i in sorted(range(len(jobs)), key=lambda k: len(jobs[k].ids)):
        if len(queue) >= 12 or (len(queue) + 1) * len(jobs[i].ids) > 3072:
            assert queue
            yield queue
            queue = []
        queue.append(i)
    if queue:
        yield queue


def catalogue(book, items):
    records = {
        d["n"]: d
        for d in prior.rows(prior.read("teach", s.TRAIN), course.previous.EXAMPLES)
    }
    groups = [[], [], []]
    for r in items:
        old = records[r["n"]]
        assert old["key"] == r["key"]
        a, b = (
            sight.Query.from_ids(book, q["ids"], q["before"]) for q in old["queries"]
        )
        assert a.blind(book) == b.blind(book)
        for g, q in zip(groups, (a, b, a.blind(book)), strict=True):
            g.append(q)
    return groups


def main(pin):
    t, b = s.begin("observe", *CODE, c.check(s.path("course"), pin), gpu=True)
    data = s.read("course", pin)
    items = list(s.rows(data, course.TARGETS))
    assert len(items) == data["pairs"]
    meter = write.prior.original.earlier.energy.energy()
    start = perf_counter()
    body, pen, frozen = write.restore()
    torch.cuda.synchronize()
    loaded = perf_counter() - start
    groups = catalogue(pen.book, items)
    # Separate the padding schedules of pages and complete requests.
    jobs = groups[0] + groups[1] + groups[2]
    n = len(items)
    complete = list(batches(jobs[: 2 * n]))
    isolated = [[j + 2 * n for j in batch] for batch in batches(jobs[2 * n :])]
    plan = complete + isolated
    index = [None] * len(jobs)
    stats = dict(audited=0, clipped=0, cells=0, products=0, marks=0)

    def save(f):
        for j, rows in enumerate(plan):
            audit = j % 32 == 0 or j == len(plan) - 1 or j == len(complete)
            batch = [jobs[i] for i in rows]
            measured = sight.observe(pen.net, pen.book, batch, verify=audit)
            for i, q, (z, x, ids) in zip(rows, batch, measured, strict=True):
                case = items[i % n]
                assert index[i] is None and z.shape == (case["runs"], sight.HEADS)
                assert x.shape == (case["glyphs"], sight.AUX) and ids.shape == (len(x),)
                assert np.array_equal(np.unique(ids), np.arange(len(z)))
                stats["audited"] += int(audit)
                stats["clipped"] += int((np.abs(z) == 127).sum())
                stats["products"] += z.size
                stats["marks"] += len(ids)
                stats["cells"] += len(q.ids)
                off = f.tell()
                for a in (z, x, ids):
                    f.write(a.tobytes())
                index[i] = dict(row=i % n, position=i // n, offset=off, end=f.tell())
            if j % 64 == 0:
                print(j, len(plan), f.tell(), flush=True)

    files = {BANK: c.install(s.W / BANK, save)}
    assert (
        all(index)
        and stats["marks"] == 3 * data["glyphs"]
        and stats["products"] == 3 * data["runs"] * sight.HEADS
    )
    assert write.prior.training.frozen(body) == frozen
    files[ROWS] = c.rows(s.W / ROWS, index)
    s.finish(
        "observe",
        t,
        b,
        board=meter,
        course=pin,
        files=files,
        body=frozen,
        restore=loaded,
        read_batches=len(complete),
        before_batches=len(isolated),
        observations=len(index),
        **stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
