"""Train on the supplied documents without consulting publisher passage choices."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from rapidfuzz.distance import LCSseq
from . import study as s, passages as h
from .study import o, c
from .passages import ink

GROUP = 4
WINDOW = 224
END = 48
TABLE = np.dtype(
    [
        ("q", "<u2", 80),
        ("y", "<u2", END),
        ("x", "<u2", (GROUP, WINDOW)),
        ("recall", "u1", GROUP),
        ("starts", "u1", (GROUP, WINDOW // 8)),
        ("collection", "u1"),
        ("line", "<u4"),
        ("index", "<i4", (GROUP, 3)),
    ]
)


def checkmarks(meta):
    pages = list(s.records(meta, "pages.gz"))
    assert len(pages) == meta["rows"]
    held = np.load(s.file(meta, "pages.npy"), allow_pickle=False)
    return held, pages


class Shield:
    """Use held pictures only for rejecting training inputs."""

    def __init__(self, pages):
        self.q = {r["q"] for r in pages}
        self.norm = {r["norm"] for r in pages}
        self.whole = {p for r in pages for p in [*r["windows"], r["original"]]}
        self.spot = {z for p in self.whole for z in h.aligned(p)}
        self.cases = Counter()

    def offer(self, q, normalized):
        if q in self.q or normalized in self.norm:
            self.cases["held_question"] += 1
            return False
        return True

    def clear(self, x):
        if x in self.whole:
            self.cases["whole"] += 1
            return False
        if h.contains(x, self.spot):
            self.cases["anchor"] += 1
            return False
        return True


def choose(q, y, lines, generator):
    """Subsequence recall label, hard negatives and one random contrast."""
    scores = [LCSseq.similarity(y, p) for p in lines]
    if max(scores) == 0:
        return []
    best = max(range(len(lines)), key=lambda j: (scores[j], y in lines[j]))
    similarity = h.overlap(q)
    order = sorted(
        (j for j in range(len(lines)) if j != best), key=lambda j: -similarity(lines[j])
    )
    # A negative cannot carry an equally good label, unless all labels tie.
    exact = y in lines[best]
    neg = next(
        (
            j
            for j in order
            if (y not in lines[j] if exact else scores[j] < scores[best])
        ),
        None,
    )
    picked = [best]
    if neg is not None:
        picked.append(neg)
        order.remove(neg)
    if order:
        picked.append(order.pop(0))
    if order:
        picked.append(order.pop(generator.randrange(len(order))))
    if order and len(picked) < GROUP:
        picked.append(order[0])
    generator.shuffle(picked)
    return [(lines[j], scores[j]) for j in picked]


def starts(x, y):
    bits = 0
    a = x.find(y)
    while a >= 0:
        bits |= 1 << a
        a = x.find(y, a + 1)
    return bits.to_bytes(WINDOW // 8, "little")


def ids(text):
    return np.frombuffer(text.encode("utf-16le"), "<u2")


def pack(q, y, addresses, group, source, line):
    out = np.zeros(1, dtype=TABLE)[0]
    out["q"][: len(q)] = ids(q)
    out["y"][: len(y)] = ids(y)
    out["collection"] = source
    out["line"] = line
    out["index"].fill(-1)
    for i, (p, n) in enumerate(group):
        out["x"][i, : len(p)] = ids(p)
        out["index"][i] = addresses[p]
        out["recall"][i] = n
        out["starts"][i] = np.frombuffer(starts(p, y), "u1")
    return out


def offer(record, source, line, screen, marks, gen, stat):
    stat["offered"] += 1
    q = h.grammar(record)
    if not q:
        return
    stat["type"] += 1
    query = marks.print(q)
    if "\0" in query or not screen.offer(query, ink.normalized(q)):
        return
    label = next(
        (
            r
            for a in record["answers"]
            if 0 < len(v := a.strip()) <= END and "\0" not in (r := marks.print(v))
        ),
        None,
    )
    if not label:
        return
    stat["answer"] += 1
    sources = h.windows(record, marks, stat)
    valid = [p for p in sources if screen.clear(p)]
    stat["windows"] += len(valid)
    if len(valid) < 2:
        return
    group = choose(query, label, valid, gen)
    if not group:
        return
    assert 2 <= len(group) <= GROUP
    stat["retained"] += 1
    stat["choices"] += len(group)
    stat["chosen_cells"] += sum(len(u) for u, _ in group)
    stat["questions"] += len(query)
    stat["replies"] += len(label)
    stat["complete"] += int(any(label in x for x, _ in group))
    return pack(query, label, sources, group, source, line)


def generate(screen, marks, stat):
    from random import Random

    generator = Random(s.SEED)
    buf = bytearray()
    with ZipFile(o.DU) as z:
        for idx, name in enumerate(("search", "zhidao")):
            member = "raw/trainset/" + name + ".train.json"
            with z.open(member) as f:
                for i, raw in enumerate(f):
                    result = offer(
                        c.orjson.loads(raw),
                        idx,
                        i,
                        screen,
                        marks,
                        generator,
                        stat[name],
                    )
                    if result is not None:
                        buf.extend(result.tobytes())
                    if i % 10000 == 9999:
                        print(
                            name,
                            i + 1,
                            stat[name]["retained"],
                            stat[name]["complete"],
                            dict(screen.cases),
                            flush=True,
                        )
    return np.frombuffer(buf, dtype=TABLE)


def limit(table, prefix, tiles):
    """Discard unused rows and reindex in byte order. No reserved-only row survives."""
    used = np.zeros(len(tiles) + 1, dtype=bool)
    used[: prefix + 1] = True
    for k in ("q", "y", "x"):
        used[table[k]] = True
    extras = sorted(
        (j for j in np.flatnonzero(used) if j > prefix),
        key=lambda j: bytes(tiles[j - 1]),
    )
    keep = np.concatenate((np.arange(prefix + 1), np.asarray(extras, dtype=int)))
    remap = np.zeros(len(used), dtype=np.uint16)
    remap[keep] = np.arange(len(keep))
    for k in ("q", "y", "x"):
        table[k] = remap[table[k]]
    return tiles[keep[1:] - 1]


def back(raw):
    return raw.tobytes().decode("utf-16le").rstrip("\0")


def verify(table, n):
    total = 0
    for start in range(0, len(table), 1024):
        rows = table[start : start + 1024]
        x = rows["x"]
        assert max(x.max(), rows["q"].max(), rows["y"].max()) <= n
        members = (x[:, :, 0] > 0).sum(1)
        assert (members >= 2).all() and (rows["recall"].max(1) > 0).all()
        assert np.array_equal(rows["index"][:, :, 0] >= 0, x[:, :, 0] > 0)
        has = rows["starts"].any(axis=(1, 2))
        total += int(has.sum())
        # Independent enumeration of exact occurrences, including overlapping runs.
        for r in rows:
            y = back(r["y"])
            for v, f, places in zip(r["x"], r["recall"], r["starts"], strict=True):
                p = back(v)
                assert 0 <= f <= len(y) and (not p or 12 <= len(p) <= WINDOW)
                expected = sum(
                    1 << j for j in range(len(p) - len(y) + 1) if p.startswith(y, j)
                )
                assert int.from_bytes(places.tobytes(), "little") == expected
    return total


def main(pin):
    t, b = s.begin("lessons", s.path("reserve"), s.R / "lessons.py", *h.SOURCES)
    roster = s.sources()
    data = s.read("reserve", pin)
    tiles, pages = checkmarks(data)
    top = roster["bank"]
    assert np.array_equal(h.array(roster, "tiles"), tiles[:top])
    shield = Shield(pages)
    marks = h.Marks(tiles)
    stats = {name: Counter() for name in ("search", "zhidao")}
    table = generate(shield, marks, stats)
    assert sum(x["offered"] for x in stats.values()) >= 192230
    assert len(table) == sum(x["retained"] for x in stats.values()) > 0
    inkset = limit(table, top, marks.matrix())
    files = {}
    h.manifest(files, "lessons.npy", table)
    h.manifest(files, "paint.npy", inkset)
    stored = np.load(
        s.file(dict(files=files), "lessons.npy"), allow_pickle=False, mmap_mode="r"
    )
    assert np.array_equal(stored, table)
    complete = verify(stored, len(inkset))
    assert complete == sum(x["complete"] for x in stats.values())
    print(stats, dict(shield.cases), top, len(inkset), flush=True)
    s.publish(
        "lessons",
        t,
        b,
        reserve=pin,
        files=files,
        rows=len(table),
        exact=complete,
        old=top,
        bank=len(inkset),
        collections=stats,
        rejected=shield.cases,
        seed=s.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
