"""Source-only preparation for reading questions across candidate documents.

The route label is the set of supporting articles. No answer wording enters
learning. The validation iterator cannot project either kind of label.
"""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from radial.ilm.paper import BookInput
from research.glyph_law import inputs as src
from research.stream_exam_kit import save_rows, load_rows
from research.stream_held import norm
from research.stream_legend import read, write, sha
from research.reading_transfer import overlap, corpus

PUB = Path("evidence/stream-v1/reading-across-pages")
PRIVATE = Path(".local/stream-v1/reading-across-pages")
DATA = PRIVATE / "originals"
ROOT = PRIVATE / "projection"
FILES = PUB / "files.json"
PROTOCOL = PUB / "protocol.md"
REPORT = PUB / "sources.json"
TARGET = ROOT / "validation.jsonl.gz"
LESSONS = ROOT / "learning.jsonl.gz"
RULE = "ce0742d7d2a148fd183f201504e64e3177adb41753f8a01e27dbb9a1de7867ac"
SETS = "abc1d55bbfb109314a0ea577178c4a3f6b7de83af380379440be9f5c7a05ce57"
INHERITED = "1ac3ae22ad649dc1b48c40fc0f579afaaf1713558b45fdb106062a65ecb3d761"
N_TRAIN = 90447
N_DEV = 7405
SEED = 603000
COUNT = 256
LIMIT = 16
CODE = tuple(dict.fromkeys(("research/reading_across_pages/data.py", *corpus.SCRIPTS)))
PAYLOAD = ("pixels.npy", "widths.npy", "keys", "learning.jsonl.gz", "validation.jsonl.gz")


def digest(s):
    return sha256(s.encode("utf8")).hexdigest()


def files():
    if not __debug__ or sha(PROTOCOL) != RULE or sha(FILES) != SETS:
        raise ValueError("Check registration")
    paths = []
    for x in read(FILES)["files"]:
        p = DATA / Path(x["path"]).name
        if p.stat().st_size != x["bytes"] or sha(p) != x["sha"]:
            raise ValueError(p.name)
        paths.append(p)
    return paths


def documents(pack):
    names, body = pack["title"], pack["sentences"]
    return [(a, "".join(b)) for a, b in zip(names, body, strict=True)]


def sources(paths, train=False):
    columns = ["id", "question", "context"]
    if train:
        columns.append("supporting_facts.title")
    for path in paths:
        if path.name.startswith("train-") != train:
            raise ValueError("Incompatible split")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=columns, batch_size=256, use_threads=False):
            assert set(batch.schema.names) == set(columns[:3] + (["supporting_facts"] if train else []))
            for row in batch.to_pylist():
                d = documents(row.pop("context"))
                ans = tuple(dict.fromkeys(row.pop("supporting_facts")["title"])) if train else None
                yield row["id"], row["question"], d, ans


def fingerprint(question, books):
    h = sha256()
    for x in [question] + [k for t in books for k in t]:
        b = x.encode("utf8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def selection(ids):
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated ID")
    return sorted(range(len(ids)), key=lambda j: digest(f"print/{SEED}/" + ids[j]))[:COUNT]


def support(names, answers):
    if len(answers) != 2 or answers[0] == answers[1] or any(names.count(k) != 1 for k in answers):
        return None
    return sorted(names.index(k) for k in answers)


def raster(symbols):
    ink = BookInput("trained")
    abc = ink.symbols.alphabet.spelling
    order = sorted(symbols)
    cells = [abc.cell(x) for x in order]
    for j in range(0, len(order), 640):
        actual = ink.stream("".join(order[j : j + 640])).blind().visual.cells
        assert [g.rgba for g in actual] == [g.rgba for g in cells[j : j + 640]]
    assert all((c.width, c.height) == (32, 32) for c in cells)
    rows = sorted(set(c.rgba for c in cells), key=lambda b: (sha256(b).digest(), b))
    assert 0 < len(rows) < 65536
    p = np.frombuffer(b"".join(rows), dtype="u1").reshape(-1, 32, 32, 4)
    assert np.all(p[:, :, :, 3] == 255) and np.all(p[:, :, :, 0, None] == p[:, :, :, :3])
    names = {a: i + 1 for i, a in enumerate(rows)}
    return (
        p[..., 0].copy(),
        {ord(k): names[c.rgba] for k, c in zip(order, cells, strict=True)},
        sum(k not in abc.tiles.table for k in order),
    )


class Library:
    def __init__(self):
        self.index = {}
        self.symbols = set(" ")
        self.total = 0

    def field(self, s):
        if s not in self.index:
            self.symbols.update(s)
            self.index[s] = len(self.index)
            self.total += len(s)
        return self.index[s]

    def encode(self, question, books):
        return [self.field(question), [[self.field(x), self.field(y)] for x, y in books]]

    def write(self):
        pixels, lookup, escapes = raster(self.symbols)
        widths = np.asarray([len(v) for v in self.index], "<u4")
        lookup_index = np.zeros(0x110000, dtype="<u2")
        for k, v in lookup.items():
            lookup_index[k] = v
        np.save(ROOT / "pixels.npy", pixels, allow_pickle=False)
        np.save(ROOT / "widths.npy", widths, allow_pickle=False)
        n = 0
        with (ROOT / "keys").open("xb") as f:
            for s in self.index:
                # One vectorized exact table lookup per scalar. This stream has
                # only physical positions. The spelling map is never serialized.
                labels = lookup_index[np.frombuffer(s.encode("utf-32le"), "<u4")]
                assert len(labels) == len(s) and np.all(labels)
                n += len(labels)
                f.write(labels.tobytes())
        assert n == self.total == int(widths.sum())
        return dict(
            fields=len(widths),
            positions=n,
            longest=int(widths.max()),
            pixels=len(pixels),
            codes=len(lookup),
            escapes=escapes,
            aliases=len(lookup) - len(pixels),
            space=lookup[32],
            white=sorted((np.flatnonzero((pixels == 255).all(axis=(1, 2))) + 1).tolist()),
        )


def prepare(paths, old):
    lib = Library()
    dev = []
    ids = []
    dev_questions = set()
    dev_bodies = set()
    for num, (key, q, pages, answers) in enumerate(sources(paths[-1:])):
        assert answers is None
        record = dict(id=key, order=num, source=fingerprint(q, pages), fields=lib.encode(q, pages))
        dev.append(record)
        ids.append(key)
        dev_questions.add(norm(q))
        dev_bodies.update(norm(s) for _, s in pages)
    assert len(dev) == N_DEV
    subset = selection(ids)
    prints = {i: j for j, i in enumerate(subset)}
    print("sealed source order", len(dev), len(dev_questions), len(dev_bodies), flush=True)
    overlaps = dict(question=set(), body=set())

    def hit(s, book):
        return digest(norm(s)) in book

    for entry in load_rows(corpus.ROWS, old["private"][corpus.ROWS.name]):
        q = norm(entry["question"])
        b = norm(entry["passage"])
        if q in dev_questions:
            overlaps["question"].add(digest(q))
        if b in dev_bodies:
            overlaps["body"].add(digest(b))
    check = overlap.Screen()

    @lru_cache(maxsize=300000)
    def safe(text):
        return check.check(text)

    training = set()
    reasons = Counter()
    lengths = Counter()
    train_bodies = set()
    print("screen ready", len(overlaps["question"]), flush=True)

    def lessons():
        for i, (key, q, books, y) in enumerate(sources(paths[:-1], True)):
            if i % 10000 == 0:
                print("training source", i, reasons["accepted"], flush=True)
            if not key or key in training:
                raise ValueError("Repeated training key")
            training.add(key)
            pair = support([t for t, _ in books], y)
            excluded = None
            if not (3 <= len(books) <= LIMIT):
                excluded = "size"
            elif pair is None:
                excluded = "ambiguous"
            elif norm(q) in dev_questions:
                excluded = "development_question"
            elif not q.strip() or any(not v.strip() for b in books for v in b):
                excluded = "blank"
            else:
                excluded = check.check(q, True)
                if not excluded:
                    for title, s in books:
                        excluded = safe(title) or safe(s)
                        if excluded:
                            break
            if excluded:
                reasons[excluded] += 1
                continue
            reasons["accepted"] += 1
            lengths[len(books)] += 1
            for _, s in books:
                b = norm(s)
                if b in dev_bodies:
                    train_bodies.add(digest(b))
            yield dict(id=key, order=i, fields=lib.encode(q, books), pair=pair)

    train_hash = save_rows(LESSONS, lessons())
    safe.cache_clear()
    assert len(training) == N_TRAIN == sum(reasons.values())
    counts = Counter()
    sizes = Counter()
    for row, (key, q, books, y) in zip(dev, sources(paths[-1:]), strict=True):
        assert row["id"] == key and row["source"] == fingerprint(q, books) and y is None
        row.update(
            print_order=prints.get(row["order"]),
            seen_question=hit(q, overlaps["question"]),
            seen_body=any(hit(s, overlaps["body"]) for _, s in books),
            index_body=any(hit(s, train_bodies) for _, s in books),
        )
        for f in ("seen_question", "seen_body", "index_body"):
            counts[f] += int(row[f])
        sizes[len(books)] += 1
    eval_hash = save_rows(TARGET, dev)
    print("writing physical inventory", len(lib.symbols), len(lib.index), flush=True)
    bank = lib.write()
    return dict(
        learning=train_hash,
        validation=eval_hash,
        pictures=bank,
        protection=check.stats,
        train=dict(reasons),
        train_sizes=dict(lengths),
        dev_sizes=dict(sizes),
        reused=dict(counts),
        ids_in_both=len(training.intersection(ids)),
        overlapping_questions=len(overlaps["question"]),
        overlapping_old_passages=len(overlaps["body"]),
        overlapping_body=len(train_bodies),
        receipt=digest(" ".join(ids[i] for i in subset)),
        printed=len(subset),
        qualified=reasons["accepted"] >= 20000,
    )


def verify(pin, *, full=True):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Authenticate the complete projection")
    z = read(REPORT)
    assert z["qualified"] and z["protocol"] == sha(PROTOCOL) == RULE
    assert z["code"] == {k: sha(k) for k in CODE} and z["supplied"] == sha(FILES) == SETS
    assert z["history"] == sha(corpus.OUT) == INHERITED and set(z["files"]) == set(PAYLOAD)
    if full:
        assert z["files"] == {k: sha(ROOT / k) for k in PAYLOAD}
    return z


class Pictures:
    """The index needs the exact equivalence classes. It never loads their names."""

    def __init__(self, z):
        self.pixels = np.load(ROOT / "pixels.npy", allow_pickle=False)
        w = np.load(ROOT / "widths.npy", allow_pickle=False)
        self.bounds = np.r_[np.int64(0), w.astype(np.int64).cumsum()]
        self.keys = np.memmap(ROOT / "keys", dtype="<u2", mode="r")
        assert self.bounds[-1] == len(self.keys) == z["pictures"]["positions"]
        self.space = z["pictures"]["space"]
        self.white = z["pictures"]["white"]

    def __getitem__(self, key):
        if not 0 <= key < len(self.bounds) - 1:
            raise IndexError(key)
        return self.keys[self.bounds[key] : self.bounds[key + 1]]

    def fields(self, row):
        i, books = row["fields"]
        return self[i], [(self[a], self[b]) for a, b in books]


def main(expected):
    t = perf_counter()
    cg = src.bounds(10, False)
    if expected != RULE or ROOT.exists() or REPORT.exists():
        raise ValueError("Start with the registered source only")
    paths = files()
    old = corpus.verified(INHERITED)
    z = prepare(paths, old)
    z.update(
        protocol=RULE,
        supplied=SETS,
        history=INHERITED,
        code={k: sha(k) for k in CODE},
        files={k: sha(ROOT / k) for k in PAYLOAD},
    )
    assert z["files"][LESSONS.name] == z["learning"] and z["files"][TARGET.name] == z["validation"]
    z["cost"] = src.receipt(cg, t)
    assert not z["cost"]["swap_bytes"] and z["cost"]["seconds"] < 5400
    write(REPORT, z)
    print("source", z["train"], z["dev_sizes"], z["qualified"], flush=True)
    print("terminal", sha(REPORT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
