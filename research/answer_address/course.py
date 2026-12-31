"""Recover both courses in original order and re-index the numeral addresses.

A page is physically projected even when its supervision requests a quote.
The article branch receives no answer-type hint or corpus feature.
"""

from hashlib import sha256
import sys
from tempfile import TemporaryDirectory
import numpy as np
from equisymbol import number_places as g
from research.reading_windows import build
from research.paragraph_arithmetic import course as ar
from . import study as s
from .study import articles, calc, c

DIGESTS = "train-strings.gz"


def dependencies():
    return [
        *ar.dependencies(),
        s.R / "course.py",
        articles.path("course"),
        calc.path("course"),
        calc.R / "course.py",
        "research/reading_transfer/overlap.py",
        "research/visual_support/course.py",
        "research/visual_evidence/project.py",
        "equisymbol/direct_reader.py",
    ]


def course_data():
    data = articles.read("course", s.LESSONS)
    numbers = calc.read("course", s.NUMBERS)
    assert numbers["verified"]
    c.verify(data["files"])
    for name in numbers["files"]:
        calc.file(numbers, name)
    return data, numbers


def project(part, rows, ids, keys, order, folder):
    w = articles.W / build.BAG / part
    with np.load(w / "index.npz", allow_pickle=False) as data:
        sites = data["targets"]
        meta = data["records"]
        blocks = data["data"]
    no = np.maximum.reduceat(sites.max(1), meta[:, 0]) < 0
    assert np.array_equal(no, np.array([r["absent"] for r in rows]))
    actual = np.memmap(w / "marks", mode="r", dtype="<i2").reshape(-1, 3)
    h = sha256()
    n = len(rows)
    assert len(meta) == n
    m = g.MAXIMUM
    view = np.full((n, m), -1, dtype="<i2")
    start = np.zeros_like(view)
    end = np.zeros_like(view)
    values = np.zeros((n, m), dtype="<i8")
    projection = g.Projection([int(keys[ids[ord(c)]]) for c in g.KNOWN])
    count = 0

    def encode(s):
        return np.frombuffer(
            s.translate(ids).encode("utf-16le", "surrogatepass"), "<u2"
        )

    for i, r in enumerate(rows):
        if i % 40000 == 0:
            print(part, i, flush=True)
        first, nb, _, q, p = map(int, meta[i])
        h.update(r["id"].encode())
        assert q == len(r["question"]) and p == len(r["passage"])
        question = encode(r["question"])
        ink = encode(r["passage"])
        assert len(ink) == p and len(question) == q
        plan = ar.net.windows(p, q)
        assert len(plan) == nb
        # Compare every glyph, not just the matched numbers.
        for j, v in enumerate(plan):
            off, a, b, left, right, parent, _ = map(int, blocks[first + j])
            assert (a, b, left, right, parent) == (q, v.size, *v.bounds, i)
            x = actual[off : off + a + b, 0]
            assert np.array_equal(question, x[:q]) and np.array_equal(
                ink[v.origin : v.end], x[q:]
            )
            count += len(x)
        positions = list(g.scan(projection(keys[ink])))[:m]
        assert positions == list(g.scan(g.spelling(r["passage"])))[:m]
        for j, (z, pos) in enumerate(
            zip(ar.address(p, q, positions), positions, strict=True)
        ):
            view[i, j], start[i, j], end[i, j] = z
            values[i, j] = pos.value
    assert h.hexdigest() == order and count == len(actual)
    name = part + ".npz"
    np.savez_compressed(
        folder / name, view=view, first=start, last=end, values=values, absent=no
    )
    return name, dict(
        n=n,
        absent=int(no.sum()),
        views=len(blocks),
        maximum=int(meta[:, 1].max()),
        marks=count,
        addresses=int((view >= 0).sum()),
        with_digits_or_number_words=int((view[:, 0] >= 0).sum()),
        digest=order,
    )


def ledger(rows, number):
    for k, samples in [
        ("articles", rows),
        ("calculations", calc.rows(number, "train/inputs.gz")),
    ]:
        for r in samples:
            yield [k, c.identity(r["passage"]), c.identity(r["question"])]


def main(plan):
    assert __debug__ and s.PLAN == plan
    t, b = s.begin("course", *dependencies())
    auth, numbers = course_data()
    splits, exclusions = build.filtered()
    assert exclusions == auth["unavailable"]
    chars = set(g.KNOWN)
    for batch in splits.values():
        for item in batch:
            chars.update(item["question"])
            chars.update(item["passage"])
    # A course has one alphabet shared between train and calibration.
    with TemporaryDirectory(dir=s.W) as work:
        from pathlib import Path

        folder = Path(work)
        ids, inventory, _, keys = build.table(chars, folder)
        assert inventory == auth["inventory"]
        assert (
            c.sha(folder / "bank.npy")
            == auth["files"][str(articles.W / build.BAG / "bank.npy")]
        )
        assert (
            list(map(int, (keys[ids[ord(x)]] for x in g.KNOWN)))
            == numbers["numbers"]["projection"]
        )
        reports = {}
        files = {}
        for part, rows in splits.items():
            name, reports[part] = project(
                part, rows, ids, keys, auth["source_order"][part], folder
            )
            assert not (s.W / name).exists()
            (folder / name).rename(s.W / name)
            files[name] = c.sha(s.W / name)
    files[DIGESTS] = c.rows(s.W / DIGESTS, ledger(splits["train"], numbers))
    assert sum(1 for _ in c.consume(s.W / DIGESTS, files[DIGESTS])) == 231446
    assert (
        reports["train"]["n"],
        reports["train"]["absent"],
        reports["calibrate"]["n"],
    ) == (162549, 43253, 4195)
    s.finish(
        "course",
        t,
        b,
        articles=s.LESSONS,
        arithmetic=s.NUMBERS,
        verified=True,
        cases=231446,
        partitions=reports,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
