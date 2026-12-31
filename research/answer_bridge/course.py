"""Give two second questions the same page and two different sets of correct offsets."""

from hashlib import sha256
import sys
import numpy as np

from research.answer_address import course as prev
from research.reading_windows import build
from equisymbol import number_places as g
from . import study as s, population as data
from .study import c

ROOT = s.W / "course"
ALONE = "alone"
TOGETHER = "together"


def sites(txt, word, offset):
    start = txt.find(word)
    values = []
    while start >= 0:
        values.append((start + offset, start + offset + len(word)))
        start = txt.find(word, start + 1)
    if not values:
        raise ValueError("An answer lost its physical address")
    return values


def records(pair):
    for j, r in enumerate(pair):
        w = data.request(pair, j)
        qa = data.asked(r)
        prefix = len(pair[0]["second"]) + 1
        good = sites(r["second"], r["final"], j * prefix)
        other = pair[1 - j]
        bad = sites(other["second"], other["final"], (1 - j) * prefix)
        item = dict(language="en", absent=False)
        parts = (
            ("first", w["first"], sites(r["first"], r["entity"], 0)),
            ("together", w["second"], good),
            (
                "whole",
                w["together"],
                sites(r["second"], r["final"], len(w["first"]) + 1 + j * prefix),
            ),
        )
        for q, (k, p, at) in zip(qa, parts, strict=True):
            label = r["entity"] if k == "first" else r["final"]
            assert all(p[a:b] == label for a, b in at)
            record = dict(
                **item,
                id=s.key(k, r["id"]),
                passage=p,
                question=q,
                sites=at,
                collection=k,
            )
            if k == "together":
                assert all(p[a:b] == other["final"] for a, b in bad)
                record["contrast"] = bad
            yield record


def contrast(rows, folder):
    with np.load(folder / "index.npz", allow_pickle=False) as z:
        index = z["data"]
        sites = z["targets"]
    assert len(rows) % 2 == 0
    targets = []
    for i, r in enumerate(rows):
        other = rows[i ^ 1]
        assert r["passage"] == other["passage"] and r["contrast"] == other["sites"]
        assert set(r["contrast"]).isdisjoint(r["sites"])
        _, columns = build.windows(dict(r, sites=r["contrast"]))
        targets.extend(columns)
    out = np.full((len(targets), max(map(len, targets))), -1, dtype="<i4")
    for i, values in enumerate(targets):
        out[i, : len(values)] = values
        assert set(values).isdisjoint(sites[i])
    assert out.shape[0] == len(index) and int((out >= 0).sum()) == int(
        (sites >= 0).sum()
    )
    np.save(folder / "contrast.npy", out, allow_pickle=False)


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
    groups = {ALONE: [], TOGETHER: []}
    for pair in s.rows(pop, data.TRAIN):
        for r in records(pair):
            groups[TOGETHER if r["collection"] == "together" else ALONE].append(r)
    assert (
        len(groups[ALONE])
        == 2 * len(groups[TOGETHER])
        == 4 * pop["counts"]["train"]["pairs"]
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
        if name == TOGETHER:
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
