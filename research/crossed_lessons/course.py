"""Encode both versions of page B with identical passages, positives and competitors."""

from collections import Counter
import sys
from hashlib import sha256

import numpy as np

from equisymbol import number_places as g
from research.answer_address import course as prev
from research.answer_bridge.course import contrast
from research.carried_answer.course import ALONE, TOGETHER, records
from research.reading_windows import build

from . import population as data
from . import study as s
from .study import c

ROOT = s.W / "course"
CROSSED = "crossed"


def variations(pair):
    """Share each passage, its literal target sites, and the unused candidate sites."""
    if (
        len(pair) != 2
        or pair[0]["relation"] != pair[1]["relation"]
        or not data.permit(pair)
    ):
        raise ValueError("Need two compatible questions")
    normal = list(records(pair))
    cross = []
    halves = [r for r in normal if r["collection"] == TOGETHER]
    for j, r in enumerate(halves):
        assert r["question"] == pair[j]["entity"] + " " + pair[j]["whole"]
        assert r["contrast"] == halves[1 - j]["sites"]
        prompt = pair[j]["entity"] + " " + pair[1 - j]["whole"]
        assert len(prompt) <= 256 and prompt != r["question"]
        cross.append(dict(r, id=s.key(CROSSED, r["id"]), question=prompt))
    assert len(cross) == 2 and cross[0]["passage"] == cross[1]["passage"]
    assert Counter("".join(v["question"] for v in halves)) == Counter(
        "".join(v["question"] for v in cross)
    )
    return {
        ALONE: [r for r in normal if r["collection"] != TOGETHER],
        TOGETHER: halves,
        CROSSED: cross,
    }


def numerals(part, rows, ids, keys):
    # Rebuild the number detector input from the same visual keys used in each window.
    ar = prev.ar
    w = ROOT / part
    folder = ROOT
    order = sha256("".join(r["id"] for r in rows).encode()).hexdigest()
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


def dependencies():
    return [
        s.R / "course.py",
        s.R / "population.py",
        "research/answer_bridge/course.py",
        "research/carried_answer/course.py",
        "research/carried_answer/population.py",
        "research/carried_answer/study.py",
        "research/carried_answer/select.py",
        "tests/test_crossed_lessons.py",
        s.path("population"),
        *prev.dependencies(),
        build.s.R / "build.py",
        "research/visual_language/cache.py",
        s.E / "phrase_runs.cpp",
        "radial/stream_attention_transfer.py",
    ]


def main(pin):
    t, b = s.begin("course", *dependencies())
    pop = s.read("population", pin)
    assert pop["qualification"] and pop["verified"]
    assert pop["training"]["pairs"] >= 4096 and pop["development"]["pairs"] >= 48
    groups = {ALONE: [], TOGETHER: [], CROSSED: []}
    for pair in s.rows(pop, data.TRAIN):
        for k, items in variations(pair).items():
            groups[k].extend(items)
    assert (
        len(groups[ALONE])
        == 2 * len(groups[TOGETHER])
        == 2 * len(groups[CROSSED])
        == 4 * pop["training"]["pairs"]
    )
    assert len({v["id"] for sub in groups.values() for v in sub}) == sum(
        map(len, groups.values())
    )
    chars = set(g.KNOWN)
    for rows in groups.values():
        for r in rows:
            chars.update(r["question"])
            chars.update(r["passage"])
    ROOT.mkdir()
    ids, inventory, vocab, keys = build.table(chars, ROOT)
    geom = build.geometry()
    np.save(ROOT / "geometry.npy", geom, allow_pickle=False)
    encoded = {}
    for name, rows in groups.items():
        folder = ROOT / name
        meta = build.encode(rows, folder, ids, vocab, keys, geom)
        if name != ALONE:
            contrast(rows, folder)
        _, numbers = numerals(name, rows, ids, keys)
        encoded[name] = dict(physical=meta, operands=numbers)
    files = {
        str(p.relative_to(s.W)): c.sha(p)
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
    }
    s.finish(
        "course",
        t,
        b,
        population=pin,
        files=files,
        inventory=inventory,
        counts=encoded,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
