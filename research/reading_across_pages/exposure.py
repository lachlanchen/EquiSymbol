"""Compare complete visible fields with training, excluding all-white marks."""

from __future__ import annotations
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import addresses as a
from . import data

RULE = "6c3fda5389502d0420fb898a975ad7fba8056b03d93645e8bffb682796270e22"
OUT = data.PUB / "exposure.json"
PRIVATE = data.PRIVATE / "exposure.jsonl.gz"


def fields(book):
    """Each source id has one original bitmap sequence in this physical projection."""
    keep = np.ones(65536, dtype=bool)
    keep[list(book.white)] = False

    @lru_cache(None)
    def code(i):
        raw = np.asarray(book[i])
        assert raw.dtype == np.uint16 and raw.ndim == 1
        return raw[keep[raw]].tobytes()

    return code


def training(code, rows):
    questions, known, targets = set(), set(), set()
    n = 0
    for row in rows:
        q, books = row["fields"]
        questions.add(code(q))
        for title, body in books:
            known.update((code(title), code(body)))
        a, b = row["pair"]
        targets.add(tuple(sorted((code(books[a][1]), code(books[b][1])))))
        n += 1
    return questions, known, targets, n


def seen(meta, pair, code, bank):
    questions, known, targets, _ = bank
    q, books = meta["fields"]
    any_q = code(q) in questions
    if pair is None:
        return dict(
            titles=None,
            bodies=None,
            question=any_q,
            coincident=False,
            new=False,
            strict=False,
        )
    titles, bodies = zip(*(books[k] for k in pair), strict=True)

    def count(cells):
        return sum(code(key) in known for key in cells)

    names, text = count(titles), count(bodies)
    coincidence = tuple(sorted(map(code, bodies))) in targets
    assert not coincidence or text == 2
    clean = not (any_q or text or meta["seen_question"] or meta["seen_body"])
    return dict(
        titles=names,
        bodies=text,
        question=any_q,
        coincident=coincidence,
        new=clean,
        strict=clean and not names,
    )


def grouping(rows):
    def members(flags):
        sample = [r for r in rows if flags(r["flags"])]
        return dict(
            **a.stats(sample),
            f1={
                name: math.fsum(r["scores"][name]["f1"] for r in sample)
                for name in a.MODES
            },
        )

    by = {}
    for key in ("titles", "bodies"):
        by[key] = {str(n): members(lambda z: z[key] == n) for n in (0, 1, 2)}
    for k in ("question", "coincident", "new", "strict"):
        by[k] = members(lambda z: z[k])
    by["ambiguous"] = members(lambda z: z["bodies"] is None)
    by["all"] = members(lambda z: True)
    for k in ("titles", "bodies"):
        assert by["ambiguous"]["size"] + sum(t["size"] for t in by[k].values()) == len(
            rows
        )
    return by


def main(verified, result, freeze):
    t = perf_counter()
    root = data.src.bounds(10, False)
    os.umask(0o077)
    if PRIVATE.exists() or OUT.exists():
        raise FileExistsError(OUT)
    a.authenticate(result, freeze)

    def bindings():
        return {
            str(k): sha(k)
            for k in (
                Path(__file__),
                Path(a.__file__),
                data.PUB / "exposure.md",
                "tests/test_collection_exposure.py",
            )
        }

    binding = bindings()
    assert binding[str(data.PUB / "exposure.md")] == RULE
    assert sha(a.OUT) == verified
    proof = read(a.OUT)
    assert proof["result"] == result and proof["freeze"] == freeze and proof["verified"]
    assert proof["bindings"][str(a.SCRIPT)] == sha(a.__file__)
    source = data.verify(a.PINS[0])
    book = data.Pictures(source)
    white = (np.flatnonzero((book.pixels == 255).all(axis=(1, 2))) + 1).tolist()
    assert book.white == white and len({p.tobytes() for p in book.pixels}) == len(
        book.pixels
    )
    code = fields(book)
    bank = training(code, load_rows(data.LESSONS, source["learning"]))
    assert bank[3] == source["train"]["accepted"]
    cases = {}
    originals = a.originals()
    for meta, ref in zip(a.paper.requests(source), originals, strict=True):
        assert meta["id"] == ref["id"]
        assert meta["source"] == data.fingerprint(
            ref["question"], data.documents(ref["context"])
        )
        pair = a.reference(ref)[0]
        cases[meta["id"]] = seen(meta, pair, code, bank)
    assert len(cases) == data.N_DEV
    visits = {"digital": [], "print": []}
    for event in load_rows(a.LEDGER, proof["ledger"]):
        event = dict(event, flags=cases[event["id"]])
        visits[event["view"]].append(event)
    summary = {}
    for mode, items in visits.items():
        summary[mode] = grouping(items)
        totals = summary[mode]["all"]
        assert a.stats(items) == proof["views"][mode]["all"]
        assert (
            len(set(r["id"] for r in items))
            == totals["size"]
            == (data.COUNT if mode == "print" else data.N_DEV)
        )
    ledger = save_rows(PRIVATE, (dict(id=k, **flags) for k, flags in cases.items()))
    for item, (k, flags) in zip(load_rows(PRIVATE, ledger), cases.items(), strict=True):
        assert item == dict(id=k, **flags)
    assert bindings() == binding and sha(a.OUT) == verified
    cost = data.src.receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            plan=RULE,
            bindings=binding,
            ledger=ledger,
            addresses=verified,
            training=dict(
                questions=len(bank[0]),
                fields=len(bank[1]),
                pairs=len(bank[2]),
                bundles=bank[3],
            ),
            views=summary,
            verified=True,
            cost=cost,
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
