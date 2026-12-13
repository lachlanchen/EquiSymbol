"""Regenerate the shared book corpus, blocking every new title family."""

from __future__ import annotations

from collections import defaultdict
import re
import sys
import time

import numpy as np

from research.stream_referents import (
    PUB,
    HOME,
    RESERVE,
    EXCLUSIONS,
    inputs,
    partition,
    scan,
    SHELF,
    h,
    cpu,
    receipt,
    read,
    write,
    sha,
    reader,
)
from research.stream_transfer_sources import restrictions, verified, collect, Encoded
from research.stream_questions import HAN
from research.stream_teacher_frames import REPORT, ACCEPT, pins

PLAN = PUB / "training.md"
OUTPUT = PUB / "books.json"
DEST = HOME / "books"
RULE = "2a90a6062469339693977ed7f780fefdf21a805e9655973560f1d30d9a6634a1"
CONTROL = "cabdfebb5b2d68b0736191205e5dfe36a7f7669d4fc9cad4a15da4211d91a456"
TEACHER = "4403e413a1f9183b2d9dbb8fc79857d6722350bfb6e553d3254f1920cd85496b"
TRAIN = ("fit", "dev")
LATIN = re.compile(r"[A-Za-z]+")
SEED = 841203


def binding(pin):
    inputs(pin)
    assert __debug__ and sha(PLAN) == RULE and sha(REPORT) == TEACHER
    verified(CONTROL)
    doc = read(REPORT)
    assert doc["code"] == pins() and sha(ACCEPT) == doc["frames"] and doc["ready"]
    return dict(
        source=pin,
        original=CONTROL,
        training=RULE,
        frames=TEACHER,
        implementation=sha(__file__),
        forms=sha("research/stream_transfer_books.py"),
    )


def excluded():
    families, words, miss = restrictions()
    plus = read(EXCLUSIONS)
    families.update(plus["families"])
    words.update(plus["questions"])
    with reader(pictures=False) as shelf:
        families.update(p.group for c in "山人日水明馬马保鸟鳥" if (p := shelf.lookup(c)))
    return families, words, miss


def entries(booked):
    vocab = []
    roles = defaultdict(list)
    counts = defaultdict(int)
    with reader(pictures=False):
        for name, p in scan(SHELF / "fit.db"):
            split = partition(p, booked[0])
            if not split or h(name) in booked[2]:
                continue
            i = len(vocab)
            c = p.head
            if len(c) == 1 and HAN.search(c):
                roles[split, "han"].append(i)
                if p.pictures:
                    roles[split, "ink"].append(i)
            elif LATIN.fullmatch(c):
                roles[split, "latin"].append(i)
            vocab.append((c, p.group, p.pictures))
            roles[split, "all"].append(i)
            counts[split] += 1
    return vocab, roles


def save(v, name):
    dest = DEST / (name + ".npz")
    assert not dest.exists()
    r = np.frombuffer(v.rows, dtype=np.int32).reshape(-1, 5)
    cells = np.frombuffer(v.positions, dtype=np.int32)
    valid = np.frombuffer(v.valid, dtype=np.int32).reshape(-1, 2)
    assert len(cells) == r[-1, 0] + r[-1, 1] and len(valid) == r[-1, 3] + r[-1, 4] and r[:, 4].min() >= 1
    np.savez(dest, cells=cells, row=r, valid=valid)
    return dict(
        requests=len(r),
        families=len(v.family),
        positions=len(cells),
        longest=int(r[:, 1].max()),
        alternatives=int(r[:, 4].max()),
        totals=v.totals,
        digest=v.seq.hexdigest(),
        sha256=sha(dest),
    )


def restore(pin):
    assert pin and sha(OUTPUT) == pin and __debug__
    doc = read(OUTPUT)
    assert doc["bindings"] == binding(doc["bindings"]["source"])
    assert all(sha(DEST / f"{k}.npz") == r["sha256"] for k, r in doc["parts"].items())
    letters = DEST / "alphabet.json"
    assert sha(letters) == doc["alphabet"]
    return doc, {v: i for i, v in enumerate(read(letters))}


def main(pin):
    t = time.perf_counter()
    root = cpu()
    links = binding(pin)
    assert not OUTPUT.exists() and not DEST.exists() and read(RESERVE)["adequate"]
    booked, held, missing = excluded()
    book = {s: Encoded() for s in TRAIN}
    names, report = collect(book, booked, held, missing)
    assert not book["fit"].family.intersection(book["dev"].family)
    assert not booked.intersection(book["fit"].family | book["dev"].family)
    assert all(i == names[c] for i, c in enumerate(names))
    DEST.mkdir(parents=True)
    write(DEST / "alphabet.json", "".join(names))
    parts = {k: save(v, k) for k, v in book.items()}
    write(
        OUTPUT,
        dict(
            bindings=links,
            alphabet=sha(DEST / "alphabet.json"),
            exclusions=[len(booked), len(held), len(missing)],
            statistics=report,
            parts=parts,
            cost=receipt(root, t),
        ),
    )
    assert restore(sha(OUTPUT))[1] == names
    print(sha(OUTPUT), [parts[k]["requests"] for k in TRAIN])


if __name__ == "__main__":
    main(*sys.argv[1:])
