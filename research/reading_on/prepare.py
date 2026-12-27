"""Physical training streams. The input table is deduplicated by exact bit equality."""

from collections import Counter, defaultdict
from array import array
from base64 import b64encode

import numpy as np
from . import study as o, origin as paint
from .study import c, u, w, s, b


def flat(raw):
    return b64encode(raw).decode("ascii")


class Book:
    """A comparison index on physical glyph identity, without lexical normalization."""

    def __init__(self):
        self.addr = {}
        self.ink = []
        self.q = defaultdict(set)
        self.p = defaultdict(set)
        self.anchors = defaultdict(set)
        self.screen = {}
        self.old = defaultdict(set)

    def intern(self, tile):
        if tile not in self.addr:
            assert len(tile) == 128 and len(self.ink) < 65534
            self.addr[tile] = len(self.ink)
            self.ink.append(tile)
        return self.addr[tile]

    def pack(self, raw):
        return array("H", (self.intern(x) for x in paint.frames(raw))).tobytes()

    def keep(self, key, p, q):
        p, q = self.pack(p), self.pack(q)
        self.q[q].add(key)
        self.p[p].add(key)
        for j in range(0, len(p) - 63, 64):
            self.anchors[p[j : j + 64]].add(key)

    def rejects(self, p, q):
        return self.scan(self.pack(p), self.pack(q))

    def scan(self, p, q, source=None):
        issues = set()
        for tag, d in (("question", self.q.get(q)), ("whole", self.p.get(p))):
            if d:
                if not source:
                    return True
                self.old[(source, tag)].update(d)
                issues.update(d)
        for j in range(0, len(p) - 63, 2):
            h = p[j : j + 64]
            if h in self.anchors:
                if not source:
                    return True
                self.old[(source, "anchor")].update(self.anchors[h])
                issues.update(self.anchors[h])
        return bool(issues)


def original_inputs(book):
    inputs = []
    targets = []
    for panel, i, group, p, q, y, all_answers, meta in paint.additional(book):
        key = panel + "/" + str(i)
        book.keep(key, p, q)
        assert (
            len(p) <= 128 * 224
            and len(q) <= 128 * 80
            and 0 < len(y) <= 128 * 48
            and y in all_answers
        )
        inputs.append(
            dict(panel=panel, i=i, p=flat(p), q=flat(q), ph=c.digest(p), qh=c.digest(q))
        )
        targets.append(
            dict(
                panel=panel,
                i=i,
                group=group,
                canonical=flat(y),
                alternatives=[flat(t) for t in all_answers],
                metadata=meta,
            )
        )
    for panel in o.PANELS:
        blocks = [x for x in inputs if x["panel"] == panel]
        for i, row in enumerate(blocks):
            for field in ("p", "q"):
                row["donor_" + field] = next(
                    (i + j) % len(blocks)
                    for j in range(1, len(blocks))
                    if blocks[(i + j) % len(blocks)][field] != row[field]
                )
    assert Counter(d["group"] for d in targets if d["panel"] == "historic") == dict(
        absent_content_ink=300, distributed_ink=94, single_span=177
    )
    return inputs, targets


def read_table(root, receipt, name):
    path = c.check(root / name, receipt["files"][name])
    if name.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    return np.fromfile(path, dtype="<u4")


def broad(book, report):
    recs = o.BROAD / "receipt.json"
    a = c.read(recs, o.PINS[recs])
    d = c.read(o.QUERY / "receipt.json", a["questions_sha256"])
    h = c.read(o.OUTPUT / "receipt.json", a["answers_sha256"])
    assert h["archive_sha256"] == report["archive_sha256"]
    assert (
        a["records"] == 191007
        and a["screened"] == h["records"] == d["records"] == 192230
    )
    bank = read_table(o.BROAD, a, "tiles.npy")
    for source, record in [(o.QUERY, d), (o.OUTPUT, h)]:
        earlier = read_table(source, record, "tiles.npy")
        assert np.array_equal(bank[: len(earlier)], earlier)
    remap = np.array([book.intern(bytes(v)) for v in bank], dtype="<u2")
    x = read_table(o.BROAD, a, "rows.npy")
    assert np.array_equal(
        read_table(o.QUERY, d, "answer_rows.npy"), np.arange(h["records"])
    )

    def stream(path, record, file, offsets):
        cells = read_table(path, record, file)
        assert (
            cells.ndim == 1
            and cells.min() > 0
            and 0 == offsets[0]
            and offsets[-1] == len(cells)
        )
        values = remap[cells]
        return lambda i: values[offsets[i] : offsets[i + 1]].tobytes()

    p = stream(o.BROAD, a, "source_handles.bin", read_table(o.BROAD, a, "offsets.npy"))
    q = stream(o.QUERY, d, "questions.npy", read_table(o.QUERY, d, "offsets.npy"))
    y = stream(
        o.OUTPUT,
        h,
        "sequence.npy",
        np.r_[0, read_table(o.OUTPUT, h, "lengths.npy").cumsum()],
    )
    assert len(x) == a["records"] and np.all(x[1:] > x[:-1])
    for i, j in enumerate(x):
        yield i, p(i), q(j), y(j)


def inherited(book, stat):
    span = w.read("course", u.SPAN)
    roster = w.read("roster", span["roster"])
    records = {
        x["i"]
        for x in c.consume(w.W / "optics" / "pages.gz", span["files"]["pages.gz"])
    }
    for i, item in enumerate(c.consume(w.W / "train.gz", roster["files"]["train.gz"])):
        if i not in records:
            continue
        name = item["source"]
        stat[name]["intervals"] += 1
        try:
            p, q, y = [
                book.pack(paint.paint(text))
                for text in (item["p"], item["q"], item["primary"]["text"])
            ]
        except ValueError:
            stat[name]["unprintable"] += 1
            continue
        overlap = book.scan(p, q, "span")
        if overlap:
            stat[name]["overlap"] += 1
            continue
        if not (
            0 < len(p) <= 2 * 384
            and 0 < len(q) <= 2 * 128
            and len(p) + len(q) <= 2 * 509
            and 0 < len(y) <= 2 * 96
        ):
            stat[name]["length"] += 1
            continue
        stat[name]["used"] += 1
        yield name, i, p, q, y


def earlier_options(book, stat):
    course = b.read("course", u.OPTION)
    roster = b.read("roster", course["roster"])
    records = {
        v["id"] for v in c.consume(b.W / "manifest.gz", course["files"]["manifest.gz"])
    }
    for item in c.consume(b.W / "train.gz", roster["files"]["train.gz"]):
        if item["id"] not in records:
            continue
        stat["option"]["checked"] += 1
        try:
            p, q = [book.pack(paint.paint(txt)) for txt in item["fields"][:2]]
        except ValueError:
            stat["option"]["unprintable"] += 1
            continue
        stat["option"]["overlap"] += int(book.scan(p, q, "option"))


def assemble(book, source):
    blob = bytearray()
    index = []
    counts = defaultdict(Counter)
    counts["broad"]["offered"] = 191007
    counts["small"]["offered"] = 2565
    ids = {}

    def add(name, i, p, q, y):
        assert (
            0 < len(p) <= 2 * 384
            and 0 < len(q) <= 2 * 128
            and len(p) + len(q) <= 2 * 509
            and 0 < len(y) <= 2 * 96
        )
        index.append(
            (
                len(blob) // 2,
                len(p) // 2,
                len(q) // 2,
                len(y) // 2,
                ids.setdefault(name, len(ids)),
                i,
            )
        )
        blob.extend(q + p + y)
        counts[name]["retained"] += 1

    for i, p, q, y in broad(book, source):
        if book.scan(p, q):
            counts["broad"]["overlap"] += 1
        else:
            add("broad", i, p, q, y)
    print("broad", counts["broad"], flush=True)
    for i, (_, p, q, y) in enumerate(paint.old("train")):
        if book.rejects(p, q):
            counts["small"]["overlap"] += 1
        else:
            add("small", i, book.pack(p), book.pack(q), book.pack(y))
    assert i + 1 == 2565
    for args in inherited(book, counts):
        add(*args)
    earlier_options(book, counts)
    assert counts["broad"]["retained"] > 180000 and counts["small"]["retained"] > 2000
    return np.frombuffer(blob, dtype="<u2"), np.asarray(index, dtype="<i4"), ids, counts


def pack_book(book, values):
    # Collapse exactly coincident PERT signatures. No reserved type allocates a site.
    scan = s.load("scan", w.OPTICS)
    meta = s.load("alphabet", scan["alphabet"])
    with np.load(c.check(s.ALPHABET, meta["shapes"]), allow_pickle=False) as z:
        tiles = np.packbits(z["tiles"][0] >= 128, axis=-1).reshape(meta["n"], 128)
    columns = np.array([book.intern(bytes(x)) for x in tiles])
    selected = set(np.unique(values).tolist()) | set(columns.tolist())
    order = sorted(selected, key=book.ink.__getitem__)
    assert len(order) < 65533
    table = np.frombuffer(b"".join(book.ink[i] for i in order), np.uint8).reshape(
        -1, 128
    )
    mapping = np.zeros(len(book.ink), dtype="<u2")
    mapping[order] = np.arange(1, len(order) + 1)
    assert np.all(mapping[columns] > 0) and np.all(mapping[values] > 0)
    return table, mapping[values], mapping[columns]


def main():
    t, bound = o.begin(
        "roster",
        o.R / "prepare.py",
        o.R / "origin.py",
        paint.FONT,
        *o.PINS,
        u.path("transfer"),
        w.path("course"),
        b.path("course"),
        s.file("scan"),
        s.file("alphabet"),
    )
    c.verify(o.PINS)
    origin = c.read(o.OLD / "preparation.json", o.PINS[o.OLD / "preparation.json"])
    c.check(o.DU, origin["archive_sha256"])
    book = Book()
    inputs, targets = original_inputs(book)
    print("inputs", book.screen, len(inputs), flush=True)
    raw, rows, sources, stat = assemble(book, origin)
    bank, values, columns = pack_book(book, raw)
    assert rows.shape[0] == sum(counts["retained"] for counts in stat.values())
    private = dict()
    for name, rows_o in (("sources.gz", inputs), ("targets.gz", targets)):
        private[name] = c.rows(o.W / name, rows_o)
        assert list(c.consume(o.W / name, private[name])) == rows_o
    for name, x in (
        ("tiles", bank),
        ("values", values),
        ("columns", columns),
        ("rows", rows),
    ):
        filename = name + ".npy"
        private[filename] = c.install(
            o.W / filename, lambda fd: np.save(fd, x, allow_pickle=False)
        )
        assert np.array_equal(x, np.load(o.W / filename, allow_pickle=False))
    inherited_flags = {
        name + "/" + role: sorted(vals) for (name, role), vals in book.old.items()
    }
    blocked = set().union(*book.old.values())
    splits = Counter(x["panel"] for x in inputs)
    clean = Counter(
        x["panel"] for x in inputs if f"{x['panel']}/{x['i']}" not in blocked
    )
    draws = sum(8 if row[4] == sources["small"] else 1 for row in rows)
    print("fit", len(rows), stat, "clean", clean, "bank", len(bank), flush=True)
    o.publish(
        "roster",
        t,
        bound,
        files=private,
        n=len(rows),
        bank=len(bank),
        matched_columns=len(set(map(int, columns))),
        symbols=len(values),
        schedule=int(draws),
        sources=sources,
        stat=stat,
        screen=book.screen,
        exposure=inherited_flags,
        panels=splits,
        clean=clean,
        archive=origin["archive_sha256"],
        targets=Counter(x["panel"] + "/" + x["group"] for x in targets),
        references=Counter(
            {
                panel: sum(
                    len(y["alternatives"]) for y in targets if y["panel"] == panel
                )
                for panel in o.PANELS
            }
        ),
    )


if __name__ == "__main__":
    main()
