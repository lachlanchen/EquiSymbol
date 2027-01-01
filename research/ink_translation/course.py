"""Pack clean and altered pages with the same visual targets. Training files only."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import random
import re
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from equisymbol.ink_translation import addresses as a
from . import book, study as s
from .study import c

DATA = "aligned.u16"
INDEX = "passes.u32"
PARTS = "schedule.json"
LABELS = ("news", "talks", "opus")
EPOCHS = 3
TARGET = 120
CHUNK = 65536
NAMES = ("clean", "altered", "reply", "meta")
DTYPE = np.dtype(
    [(k, "<u2", w) for k, w in zip(NAMES, (96, 96, TARGET, 12), strict=True)]
)
LIMIT = 8192
NOISE = 0.2
DISCARD = re.compile(r"://|www\.|[\w.+-]+@[\w.-]+\.\w{2,}|<[^<>]{1,60}>", re.I)
EN = re.compile("[a-zA-Z]")
ZH = re.compile("[一-鿿]")
ALNUM = re.compile(r"[\W_]+")


def examples(which):
    source = s.SOURCE[which]
    if which == 0:
        with gzip.open(source, "rt", encoding="utf8") as stream:
            for raw in stream:
                fields = raw.split("\t")
                yield fields if len(fields) == 2 else ("", "")
    elif which == 1:
        with ZipFile(source) as z, z.open("TED2020.en-zh_cn.en") as english, z.open(
            "TED2020.en-zh_cn.zh_cn"
        ) as chinese:
            for en, zh in zip(english, chinese, strict=True):
                yield en.decode(), zh.decode()
    else:
        assert which == 2
        for rows in pq.ParquetFile(source).iter_batches(2048, use_threads=False):
            for r in rows.to_pylist():
                x = r["translation"]
                yield x["en"], x["zh"]


def norm(x):
    return ALNUM.sub("", c.normalize(x))


def paired(en, zh):
    return norm(en), norm(zh)


def usable(en, zh):
    if not en or not zh:
        return "empty"
    if len(en) > a.MAX_SOURCE or len(zh) > a.MAX_REPLY:
        return "length"
    if (
        not en.isascii()
        or not en.isprintable()
        or not EN.search(en)
        or not ZH.search(zh)
    ):
        return "script"
    if len(en) > 8 * len(zh) + 16 or len(zh) > 2 * len(en) + 16:
        return "ratio"
    if DISCARD.search(en + zh):
        return "web"
    return None


def damage(x, neighbors, rng, single=False):
    k = rng.randrange(len(x))
    while x[k] == 32:
        k = rng.randrange(len(x))
    j = k + 1 if single else min(len(x), k + rng.randint(1, 3))
    out = bytearray(x)
    similar = not single and rng.getrandbits(1)
    for t in range(k, j):
        if x[t] != 32:
            out[t] = rng.choice(neighbors[x[t] - 33]) if similar else a.LOST
    return bytes(out), k, j, int(similar)


def shared(spans, left, right):
    q = [i for i, (a1, b1) in enumerate(spans) if max(left, a1) < min(right, b1)]
    assert q and q == list(range(q[0], q[-1] + 1))
    return q[0], q[-1] + 1


def layout(en, zh, g, table, neighbors, rng):
    try:
        y = g.chinese(zh) + [a.STOP]
    except ValueError:
        return "target_ink"
    x = en.encode("ascii")
    plain, areas = table.encode(x)
    if len(plain) > a.MAX_RUN:
        return "runs"
    for i in range(3):
        noisy, first, end, style = damage(x, neighbors, rng, i > 0)
        changed, spans = table.encode(noisy)
        if len(changed) <= a.MAX_RUN:
            break
    else:
        return "damage_overflow"
    if plain == changed:
        raise ArithmeticError("Corruption has no visual effect")
    locs = shared(areas, first, end) + shared(spans, first, end)
    return plain, changed, y, locs, style


def generate(stream, stats, description):
    teacher = a.Surface(description["grid"])
    runs = a.Runs(description["runs"])
    rng = random.Random(s.SEED + 1)
    holder = np.zeros(CHUNK, DTYPE)
    previous, seen = set(), set()
    t = 0
    for origin, key in enumerate(LABELS):
        counts = stats[key]
        for row, (raw, target) in enumerate(examples(origin)):
            counts["offered"] += 1
            en = a.printed(raw)
            zh = a.destination(target)
            reject = usable(en, zh)
            if reject:
                counts[reject] += 1
                continue
            w, z = paired(en, zh)
            u, v = (sha256(x.encode()).digest() for x in (w, z))
            if u in previous or v in seen:
                counts["duplicate"] += 1
                continue
            result = layout(en, zh, teacher, runs, description["shapes"], rng)
            if isinstance(result, str):
                counts[result] += 1
                continue
            clean, noisy, y, places, style = result
            previous.add(u)
            seen.add(v)
            obj = holder[t % CHUNK]
            for src, name in zip((clean, noisy, y), NAMES[:3]):
                obj[name][: len(src)] = src
            assert row < 1 << 32
            obj["meta"] = [
                len(clean),
                len(noisy),
                len(y),
                *places,
                origin,
                row & 65535,
                row >> 16,
                style,
                len(en),
            ]
            split = "calibration" if t % 1024 == 0 else "train"
            counts[split] += 1
            counts[split + "_reply_marks"] += len(y) - 1
            counts[split + "_source_marks"] += len(en)
            counts["similar" if style else "masked"] += 1
            if t % 8192 == 0:
                assert runs.unpack(clean) == en.encode()
                assert teacher.display(teacher.packet(y[:-1])) == zh
            t += 1
            if t % CHUNK == 0:
                stream.write(holder.tobytes())
                holder.fill(0)
                print("paired", t, key, flush=True)
        print("finished", key, dict(counts), flush=True)
    stream.write(holder[: t % CHUNK].tobytes())


def open_data(receipt):
    return np.memmap(s.file(receipt, DATA), dtype=DTYPE, mode="r")


def schedule(records, limit=LIMIT):
    meta = records["meta"].astype(np.int32)
    n = len(meta)
    w = np.maximum(meta[:, 0], meta[:, 1])
    y = meta[:, 2]
    assert ((w > 2) & (w <= a.MAX_RUN) & (y > 1) & (y <= a.MAX_REPLY + 1)).all()
    buckets = defaultdict(list)
    calibration = []
    for i, (x1, y1) in enumerate(zip(w.tolist(), y.tolist(), strict=True)):
        if i % 1024:
            buckets[((x1 + 15) // 16 * 16, min(TARGET, (y1 + 15) // 16 * 16))].append(i)
        else:
            calibration.append(i)
    assert calibration
    rng = np.random.default_rng(s.SEED + 2)
    ranges = []
    offset = 0
    series = []
    for epoch in range(EPOCHS):
        batches = []
        for (x1, y1), indices in sorted(buckets.items()):
            size = limit // max(x1, y1)
            b = rng.permutation(np.asarray(indices, dtype="<u4"))
            for a1 in range(0, len(b), size):
                batches.append((x1, y1, b[a1 : a1 + size]))
        rng.shuffle(batches)
        before = offset
        for x1, y1, b in batches:
            series.append(b)
            ranges.append([epoch, offset, len(b), x1, y1])
            offset += len(b)
        assert offset - before == n - len(calibration)
    order = np.concatenate(series)
    assert len(order) == offset
    assert np.array_equal(
        np.bincount(order, minlength=n), np.where(np.arange(n) % 1024, 3, 0)
    )
    return order, dict(batches=ranges, calibration=calibration)


def main(pin):
    t, b = s.begin(
        "course",
        s.R / "course.py",
        s.R / "book.py",
        c.check(s.path("book"), pin),
        *(c.check(p, d) for p, d in zip(s.SOURCE, s.CORPORA.values(), strict=True)),
    )
    doc = s.read("book", pin)
    table = c.read(s.file(doc, book.FILE))
    stats = {k: Counter() for k in LABELS}
    files = {}
    files[DATA] = c.install(s.W / DATA, lambda stream: generate(stream, stats, table))
    records = open_data(dict(files=files))
    order, plan = schedule(records)
    files[INDEX] = c.install(s.W / INDEX, lambda f: f.write(order.tobytes()))
    files[PARTS] = c.save(s.W / PARTS, plan)
    n = sum(d["train"] for d in stats.values())
    m = len(records) - n
    assert n > 200000 and m == sum(d["calibration"] for d in stats.values())
    assert len(order) == n * EPOCHS
    print(n, m, len(plan["batches"]), flush=True)
    s.finish(
        "course",
        t,
        b,
        book=pin,
        counts={k: dict(v) for k, v in stats.items()},
        files=files,
        train=n,
        retained=n + m,
        calibration=m,
        seed=s.SEED,
        epochs=EPOCHS,
        updates=len(plan["batches"]),
        exposures=len(order),
        exposures_changed=n,
        targets=EPOCHS
        * sum(d["train_reply_marks"] + d["train"] for d in stats.values()),
        slot_budget=LIMIT,
        record_size=DTYPE.itemsize,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
