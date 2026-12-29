"""Freeze all searches before access to any reference positions or answers."""

import sys
from time import perf_counter
import numpy as np
from equisymbol.document_eye import routes, volume_store
from . import encode, native, study as d
from .study import c

STAGE = "rank"
RANKINGS = "order.gz"


def inputs(pin):
    release = d.read("vectors", pin)
    owner = d.read("native", release["native"])
    sources = d.read("reservation", owner["reservation"])
    return release, owner, sources, d.roster(sources), d.rows(owner, native.DOCS)


def compare(entry, book, release):
    frames, vecs, _ = encode.validate(release, entry, book)
    times = []
    for j, (q, prior) in enumerate(
        zip(entry["questions"], book["answers"], strict=True)
    ):
        assert q["row"] == prior["row"] and q["ink"] == prior["ink"]
        t = perf_counter()
        earlier = {
            k: np.array([-np.inf if x is None else x for x in v], np.float64)
            for k, v in prior["scores"].items()
        }
        scores = routes.fuse(
            {**earlier, **{k: frames.scores(x[j]) for k, x in vecs.items()}}
        )
        assert set(scores) == set(d.METHODS) == set(routes.METHODS)
        ranks = {}
        for k in d.METHODS:
            assert len(scores[k]) == entry["count"]
            order, ties, ok = routes.ranking(scores[k])
            ranks[k] = dict(order=(order + 1).tolist(), ties=ties, found=ok)
        times.append(
            dict(
                group=entry["group"],
                row=q["row"],
                query=q["ink"],
                results=ranks,
                seconds=perf_counter() - t,
            )
        )
    return times


def main(pin):
    tick, bind = d.begin(
        STAGE,
        d.R / "rank.py",
        d.R / "native.py",
        d.R / "encode.py",
        d.path("vectors"),
        d.path("native"),
        d.path("reservation"),
        d.S / "routes.py",
        d.S / "paths.py",
        d.S / "volume_store.py",
    )
    release, owner, group, sources, books = inputs(pin)
    rows = []
    for entry, book in zip(sources, books, strict=True):
        directory, _ = volume_store.read(
            d.file(owner, book["name"]), book=entry["sha"], reader=owner["reader"]
        )
        assert list(directory.identities) == book["images"] and entry["count"] == len(
            book["images"]
        )
        rows.extend(compare(entry, book, release))
    assert len({r["row"] for r in rows}) == len(rows) == group["requests"]
    files = {RANKINGS: c.rows(d.W / RANKINGS, rows)}
    assert d.rows(dict(files=files), RANKINGS) == rows
    d.publish(
        STAGE,
        tick,
        bind,
        vectors=pin,
        native=release["native"],
        reservation=owner["reservation"],
        files=files,
        methods=d.METHODS,
        requests=len(rows),
        rank_s=sum(r["seconds"] for r in rows),
        comparisons=sum(
            len(r["results"]) * len(r["results"]["full"]["order"]) for r in rows
        ),
        unsupported={
            k: sum(not r["results"][k]["found"] for r in rows) for k in d.METHODS
        },
        ties={k: sum(r["results"][k]["ties"] > 1 for r in rows) for k in d.METHODS},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
