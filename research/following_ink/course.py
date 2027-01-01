"""Convert the previous course once. Pack compact source runs, gold images and addresses."""

from collections import Counter
import sys
import numpy as np
from equisymbol.ink_translation.addresses import Runs
from equisymbol.following_ink.runs import English, ALPHABET
from . import study as s, reserve, bank
from .study import c


INDEX = "roster.i32"
STORE = "addressed.i32"
# Column identifiers in the private index. The first field is an address in
# the original corpus. It never enters the neural model.
IDENT, OFFSET, SOURCE, TARGET, LETTERS, COURSE = range(6)
WIDTH = 6
CHUNK = 4096


def encode(raw, skip, transducer, reader, out, stats):
    offset = 0
    roster = []
    for begin in range(0, len(raw), CHUNK):
        keys = []
        texts = []
        for i in range(begin, min(begin + CHUNK, len(raw))):
            if i in skip:
                continue
            record = raw[i]
            bad = i % 1024 != 0 and i % 3 == 0
            size = record["meta"][int(bad)]
            marks = transducer.unpack(
                record["altered" if bad else "clean"][:size].tolist()
            )
            keys.append(i)
            texts.append(marks)
            if bad:
                stats["damaged"] += 1
        part = []
        for i, run in zip(keys, reader.many(texts), strict=True):
            record = raw[i]
            count = int(record["meta"][2])
            ids = record["reply"][:count].tolist()
            assert ids[-1] == 1 and 2 <= min(ids[:-1]) <= max(ids) < ALPHABET
            a, b, ink_length = len(run.keys), len(ids), len(run.addresses)
            assert (
                ink_length == int(record["meta"][11]) <= 240
                and a <= ink_length + reader.control
            )
            roster.append((i, offset, a, b, ink_length, int(record["meta"][7])))
            part.extend(run.keys)
            part.extend(ids)
            part.extend(run.addresses)
            offset += a + b + ink_length
        out.write(np.asarray(part, dtype="<i4").tobytes())
        if begin % (CHUNK * 32) == 0:
            print("encoded", begin, len(roster), offset, flush=True)
    assert offset < 2**31
    return np.asarray(roster, dtype="<i4")


def open_course(plan):
    index = np.memmap(s.file(plan, INDEX), mode="r", dtype="<i4").reshape(-1, WIDTH)
    data = np.memmap(s.file(plan, STORE), mode="r", dtype="<i4")
    assert len(index) == plan["retained"] and len(data) == plan["cells"]
    return index, data


def main(pin):
    t, b = s.begin(
        "course",
        s.R / "course.py",
        s.R / "bank.py",
        s.R / "reserve.py",
        s.E / "runs.py",
        c.check(s.path("reservation"), pin),
    )
    enrolled = s.read("reservation", pin)
    blocked = set(c.read(s.file(enrolled, reserve.BLOCK)))
    plan = s.read("bank", enrolled["bank"])
    reader = English(c.read(s.file(plan, bank.FILE)))
    table = Runs(s.inventory()["runs"])
    raw = s.course.open_data(s.prior("course"))
    tally = Counter()
    result = []

    def collect(fp):
        result.append(encode(raw, blocked, table, reader, fp, tally))

    files = {STORE: c.install(s.W / STORE, collect)}
    roster = result[0]
    files[INDEX] = c.install(s.W / INDEX, lambda dest: dest.write(roster.tobytes()))
    assert (
        len(roster) + len(blocked) == len(raw)
        and not np.isin(roster[:, IDENT], list(blocked)).any()
    )
    assert np.all(np.diff(roster[:, IDENT]) > 0)
    k = roster[:, IDENT] % 1024 != 0
    fit = roster[k]
    cells = int(roster[:, SOURCE : LETTERS + 1].sum())
    assert (s.W / STORE).stat().st_size == cells * 4
    stats = dict(tally)
    stats.update(
        train=len(fit),
        calibration=int((~k).sum()),
        max_source=int(fit[:, SOURCE].max()),
        max_reply=int(fit[:, TARGET].max()),
        marks=int(fit[:, LETTERS].sum()),
        inputs=int(fit[:, SOURCE].sum()),
        targets=int(fit[:, TARGET].sum()),
        training_sets=dict(
            zip(s.course.LABELS, np.bincount(fit[:, COURSE]).tolist(), strict=True)
        ),
    )
    print(stats, flush=True)
    s.finish(
        "course",
        t,
        b,
        reservation=pin,
        bank=enrolled["bank"],
        files=files,
        retained=len(roster),
        cells=cells,
        stats=stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
