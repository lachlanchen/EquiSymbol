"""Reproduce the two complete training courses and then remove answer information."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import sys
import numpy as np
from radial.ilm.paper import BookInput
from equisymbol.context_weights import CLASSES
from research.reading_windows import build as previous
from research.turn_memory import census
from . import study as s
from .study import c

DATA = "visible.npz"
CODE = s.E / "context_weights.py"
NEED = (
    s.R / "project.py",
    CODE,
    previous.s.R / "build.py",
    previous.s.path("course"),
    census.s.R / "census.py",
    census.s.path("census"),
    census.s.path("course"),
    "radial/ilm/paper.py",
)


def alphabet():
    assets, tiles = previous.dependency()
    hist = c.read(assets["phrases"])["hashes"]
    assert len(hist) == len(set(hist)) == CLASSES
    coding = {x: k + 1 for k, x in enumerate(hist)}
    press = BookInput("trained").symbols.alphabet.spelling

    class Codes(dict):
        def __missing__(self, i):
            g = press.cell(chr(i))
            key = sha256(g.rgba).hexdigest()
            value = coding.get(key, 0) if g.width == g.height == 32 else 0
            self[i] = value
            return value

    return Codes(), [assets["phrases"], *tiles]


def questions():
    book = census.s.read("census", s.CENSUS)
    walk = census.s.read("course", s.MEMORY)
    assert walk["lock"] == s.CENSUS
    order = sha256()
    rows = 0
    for story in census.s.rows(book, census.FIT):
        page = census.ink(story["story"])
        for i, item in enumerate(story["questions"]):
            q = census.ink(item["input_text"])
            order.update(census.s.key(story["id"], i).encode())
            yield 1, page, q
            rows += 1
    assert order.hexdigest() == walk["order"] and rows == 107434
    print("stories", rows, flush=True)
    parent = previous.s.read("course", s.COURSE)
    records, held = previous.filtered()
    assert held == parent["unavailable"]
    answers = records["train"]
    order = sha256()
    for example in answers:
        order.update(example["id"].encode())
        yield 0, example["passage"], example["question"]
    assert (
        order.hexdigest() == parent["source_order"]["train"] and len(answers) == 162549
    )
    print("retrieval", len(answers), flush=True)


def held(raw):
    return int.from_bytes(sha256(raw).digest()[:4], "big") % 20 == 0


def dataset(alphabet, rows):
    runs = bytearray()
    records = []
    seen = {}
    training = [set(), set()]
    count = Counter()

    @lru_cache(maxsize=8192)
    def code(text):
        # Unicode scalars here merely pack addresses into two bytes without
        # creating per-cell Python objects. All addresses come from pixels.
        raw = text.translate(alphabet).encode("utf-16le")
        assert len(raw) == 2 * len(text)
        return raw

    def place(raw):
        address = seen.get(raw)
        if address is None:
            address = len(runs) // 2
            runs.extend(raw)
            seen[raw] = address
        return address

    for label, page, q in rows:
        assert label in (0, 1) and 0 < len(page) <= 4096 and 0 < len(q) <= 256
        left, right = code(page), code(q)
        p = place(left)
        r = place(right)
        skip = held(left)
        training[label].add(p)
        records.append((p, len(page), r, len(q), label, int(skip)))
        count[("check" if skip else "train") + str(label)] += 1
    values = np.frombuffer(runs, dtype="<u2")
    index = np.asarray(records, dtype="<i4")
    assert values.max() <= CLASSES and index[:, 0].min() >= 0
    train = set(index[index[:, 5] == 0, 0].tolist())
    test = set(index[index[:, 5] == 1, 0].tolist())
    assert not train & test
    stats = dict(
        counts=dict(count),
        pages=list(map(len, training)),
        in_both=len(training[0] & training[1]),
        fit_pages=len(train),
        check_pages=len(test),
        observations=int(index.shape[0]),
        unknown=int(np.count_nonzero(values == 0)),
        marks=len(values),
        distinct=len(seen),
    )
    return index, values, stats


def main(plan):
    t, b = s.begin("project", *NEED)
    assert plan == s.LESSON
    kinds, files = alphabet()
    b.update(c.pins(files))
    index, values, stats = dataset(kinds, questions())
    assert index.shape == (107434 + 162549, 6)
    target = s.W / DATA
    stamp = c.install(target, lambda f: np.savez(f, index=index, marks=values))
    with np.load(c.check(target, stamp), allow_pickle=False) as copy:
        assert np.array_equal(copy["index"], index) and np.array_equal(
            copy["marks"], values
        )
    s.finish(
        "project",
        t,
        b,
        files={DATA: stamp},
        stats=stats,
        alphabet=len(kinds),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
