"""Build the two-field trajectories in ink, then encode the reversible compression."""

from collections import Counter
from functools import lru_cache
import sys
import numpy as np

from equisymbol.answer_runs.tape import BARRIER, BANK, SOURCE, Tape
from research.phrase_ink import learn
from research.following_ink import batches
from . import study as s, lessons
from .study import c

INDEX = "index.i32"
STORE = "course.i32"
ROSTER = "addresses.jsonl.gz"
CAP = 2048
CODE = [
    *lessons.CODE,
    *learn.BINDINGS,
    s.R / "course.py",
    c.check(s.A / "training.md", lessons.METHOD),
]


def tapes():
    return Tape.load(c.HOME)


def project(tape, lessons_):
    stats = {k: Counter() for k in ("train", "calibration")}
    rows = []
    store = []
    ledger = []
    domains = list(lessons.LIMIT)

    @lru_cache(maxsize=512)
    def compress(x):
        return tape.compress(x)

    checked = set()
    for i, x in enumerate(lessons_):
        cal = x["calibration"]
        key = (i + 1) * 1024 + int(not cal)
        name = x["domain"]
        b = stats["calibration" if cal else "train"]
        # The Chinese translations and the English paragraphs share an upstream ID.
        marks = tape.material(x["p"])
        ask = tape.material(x["q"])
        gold = tape.material(x["answer"])
        assert bool(gold) == x["yes"] and BARRIER not in gold
        if gold:
            a = x["p"].find(x["answer"])
            assert a >= 0 and marks[a : a + len(gold)] == gold
        # Build the same addressed glyphs used by the inference path.
        page = compress(marks)
        q = compress(ask)
        line = tape.prefix + page + tape.boundary + q + tape.abc.suffix
        out = compress(gold) if gold else ()
        stamp = (name, x["yes"], cal)
        if stamp not in checked and BARRIER not in marks + ask:
            result = tape.inspect(tape.ink.packet(marks), tape.ink.packet(ask))
            assert result.line == line and result.within
            assert (
                tuple(
                    tape.abc.recover(
                        tape.ink,
                        tape.ink.packet(gold),
                        [len(tape.abc.paths[k]) for k in out],
                    )
                )
                == out
            )
            checked.add(stamp)
        offset = len(store)
        rows.append(
            [key, offset, len(line), len(out) + 1, len(gold), domains.index(name)]
        )
        store.extend(line)
        store.extend(out)
        store.append(0)
        entry = dict(
            index=i,
            domain=name,
            uid=x["uid"],
            group=c.digest(x["group"]),
            source=c.digest(x["p"]),
            question=c.digest(x["q"]),
            target=c.digest(x["answer"]),
            rank=x["rank"],
            calibration=cal,
            positive=x["yes"],
            index_address=key,
        )
        ledger.append(entry)
        b.update(
            dict(
                lines=1,
                questions=len(ask),
                positive=int(x["yes"]),
                negative=int(not x["yes"]),
                glyphs=len(marks + ask),
                unseen=marks.count(BARRIER) + ask.count(BARRIER),
                marks=len(gold),
                inputs=len(line),
                answers=len(out) + 1,
            )
        )
    return (
        np.asarray(rows, dtype="<i4"),
        np.asarray(store, dtype="<i4"),
        ledger,
        {k: dict(v) for k, v in stats.items()},
        len(checked),
    )


def open_data(doc):
    ix = np.fromfile(s.file(doc, INDEX), dtype="<i4").reshape(-1, 6)
    data = np.fromfile(s.file(doc, STORE), dtype="<i4")
    assert ix[:, 2:4].sum() == len(data) and np.all(np.diff(ix[:, 0]) > 0)
    return ix, data, tapes().abc


def main(method, bank):
    assert method == lessons.METHOD and bank == s.IDENTITY["bank"]
    t, b = s.begin("course", *CODE, c.check(s.ph.path("bank"), bank))
    doc = s.ph.read("bank", bank)
    assert doc["files"]["alphabet.json"] == BANK
    inputs = lessons.publisher()
    tape = tapes()
    print("bound", len(inputs), len(tape.prefix), len(tape.boundary), flush=True)
    pool, audit = lessons.population(tape.ink)
    print(
        "enrolled", len(pool), audit["fit"], audit.get("filter_checklist"), flush=True
    )
    ix, data, ledger, details, physical = project(tape, pool)
    assert physical and len(pool) == len(ix) == len(ledger)
    longest = int((ix[:, 2] + ix[:, 3] - 1).max())
    assert longest <= 1152 and int(ix[:, 4].max()) <= 96
    files = {}
    for name, v in ((INDEX, ix), (STORE, data)):
        files[name] = c.install(s.W / name, lambda f: f.write(v.tobytes()))
    files[ROSTER] = c.rows(s.W / ROSTER, ledger)
    _, plan = batches.schedule(ix, CAP)
    print("packed", longest, len(plan), details, flush=True)
    s.finish(
        "course",
        t,
        b,
        bank=bank,
        method=method,
        files=files,
        source=SOURCE,
        inputs=inputs,
        partitions=audit,
        longest=longest,
        updates=len(plan),
        cap=CAP,
        checks=physical,
        **details,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
