"""Independently count where the occurrence-difference loss can send a gradient.

This audit uses the training portion only. Read the two historical orderings
and their stored intervals separately from each teacher. Use hashing of the
256-byte glyphs, independent of the production sort and segment operations.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np

from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha
from . import addresses as data

OUT = data.PUBLIC / "contrasts.json"


def match(raw, patches):
    lookup = {p.tobytes(): i for i, p in enumerate(patches) if i}
    assert len(lookup) == len(patches) - 1
    table = [0]
    for vector in raw[1:]:
        expected = (vector.astype("d") * 255).round().astype("u1")
        code = lookup[expected.tobytes()]
        assert np.array_equal((patches[code].astype("d") / 255).astype(raw.dtype), vector)
        table.append(code)
    return np.array(table)


def groups(row, assignment, rotation, white, result):
    """Check both teacher identity and order without using their sort keys."""
    role = ["question", "passage"]
    observed = {}
    for k, (start, chunk) in enumerate(row):
        ix = defaultdict(list)
        for i, cell in enumerate(chunk, start):
            ix[cell].append(i)
        counts = result[role[k]]
        sizes = Counter(map(len, ix.values()))
        counts.update(
            positions=len(chunk),
            groups=len(ix),
            unordered=sum((n * (n - 1) // 2) * freq for n, freq in sizes.items()),
            rank=len(chunk) - len(ix),
            singletons=sizes[1],
            doubles=sizes[2],
            longer=len(ix) - sizes[1] - sizes[2],
            blank=len(ix.get(white, [])),
            repeated_blank=len(ix.get(white, [])) if len(ix.get(white, [])) > 1 else 0,
            repeated=len(chunk) - sizes[1],
            rows_with_contrast=int(len(ix) < len(chunk)),
        )
        for members in ix.values():
            label = assignment[members[0]]
            assert label not in observed
            observed[label] = members
            n = len(members) // 2
            assert all(assignment[i] == label for i in members)
            assert [rotation[i] for i in members] == members[n:] + members[:n]
    assert len(observed) == 1 + max(observed) and min(observed) == 0


def count(row, question, positions, key, assignment, rotation, white, reserve, result):
    q = int(row["question"])
    assert q == question and len(key) == q + int(row["page"])
    groups(((0, key[:q]), (q, key[q:])), assignment, rotation, white, result)
    repeated = [i != k for i, k in enumerate(rotation)]
    assert sum(repeated) and len(key) == len(assignment) == len(rotation)
    result["sample"].update(rows=1, validation=reserve, repeated_validation=reserve * sum(repeated))
    first, n = int(row["start"]), int(row["count"])
    answers = positions[first : first + n].tolist()
    assert n and len(answers) == n
    locations = []
    for code in answers:
        a, b = divmod(code, 96)
        left, right = q + a, q + a + b
        assert q <= left <= right < len(key)
        locations.append((left, right))
    # Count a single possible boundary once per training record, even
    # if several of its valid intervals share that boundary.
    lefts = {a for a, b in locations}
    rights = {b for a, b in locations}
    body = {i for a, b in locations for i in range(a, b + 1)}
    ink = {i for i in body if key[i] != white}
    assert ink
    result["answers"].update(
        spans=n,
        rows=n > 0,
        more_than_one=n > 1,
        starts=len(lefts),
        ends=len(rights),
        repeated_starts=sum(repeated[i] for i in lefts),
        repeated_ends=sum(repeated[i] for i in rights),
        every_start_unique=not any(repeated[i] for i in lefts),
        every_end_unique=not any(repeated[i] for i in rights),
        any_pair_repeated=any(repeated[i] and repeated[j] for i, j in locations),
        neither_edge=not any(repeated[i] for i in lefts | rights),
        ink=len(ink),
        repeated_ink=sum(repeated[i] for i in ink),
        no_ink_repeated=not any(repeated[i] for i in ink),
        any_ink_repeated=any(repeated[i] for i in ink),
        shifted_answer_ink_outside=sum(repeated[i] and rotation[i] not in body for i in ink),
    )


def check(pin):
    book = data.certified(pin)
    legacy = data.index
    _, rows = legacy.certify(data.INDEX)
    patches, keys, clusters, shift, kept = data.inputs(book)
    blank = np.flatnonzero(~patches.any(1))
    assert len(blank) == 2 and blank[0] == 0
    white = int(blank[1])
    en = legacy.pairs
    zh = legacy.older
    en.old.signed(legacy.OLD)
    zh.verify(legacy.SCHEDULE)
    en.material.verify(en.SOURCE)
    english = (
        *en.old.rows(),
        np.memmap(en.old.DIR / "positions", "<u4", "r"),
        match(np.load(en.material.lens.DIR / "bank.npy", allow_pickle=False)[:, 128:], patches),
    )
    chinese = (
        np.fromfile(zh.STORE / "roster", zh.INDEX),
        np.memmap(zh.STORE / "index", "<u2", "r"),
        np.memmap(zh.STORE / "positions", "<u4", "r"),
        match(np.load(zh.STORE / "bank.npy", allow_pickle=False), patches),
    )
    details = {
        k: {s: Counter() for s in ("question", "passage", "sample", "answers")} for k in data.COLLECTIONS
    }
    at = 0
    for i, r in enumerate(rows):
        g = int(r["group"])
        source, identities, labels, bank = chinese if g else english
        field = source[int(r["row"]) * (2 if g else 1)]
        q, n = int(r["question"]), int(r["total"])
        begin = int(field["keys"])
        assert int(field["task"]) == g and int(r["first"]) == at
        ids = bank[identities[begin : begin + n]]
        target = slice(at, at + n)
        assert np.array_equal(ids, keys[target])
        full = sha256(patches[ids[q:]].tobytes()).hexdigest()
        hold = int(int(full[:16], 16) % 10 == 0)
        assert hold == kept[i]
        count(
            field,
            q,
            labels,
            ids.tolist(),
            clusters[target].tolist(),
            shift[target].tolist(),
            white,
            hold,
            details[data.COLLECTIONS[g]],
        )
        at += n
        if i % 20000 == 19999:
            print("addresses", i + 1, at, flush=True)
    assert at == len(keys)
    for name, case in details.items():
        combined = case["question"] + case["passage"]
        reference = book["groups"][name]
        assert case["answers"]["rows"] == reference["rows"]
        assert all(
            case["sample"][k] == reference[k] for k in ("rows", "validation", "repeated_validation")
        )
        for a, b in (
            ("positions", "positions"),
            ("groups", "groups"),
            ("repeated", "repeated"),
            ("unordered", "pairs"),
            ("singletons", "singleton"),
            ("doubles", "groups_two"),
            ("longer", "groups_three_or_more"),
        ):
            assert combined[a] == reference[b]
        assert combined["rank"] == reference["positions"] - reference["groups"]
    return {k: {g: dict(c) for g, c in row.items()} for k, row in details.items()}


def main(pin):
    if not __debug__ or OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    root = cpu()
    doc = check(pin)
    write(OUT, dict(source=pin, code=sha(__file__), corpora=doc, cost=receipt(root, start)))
    print("contrasts", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
