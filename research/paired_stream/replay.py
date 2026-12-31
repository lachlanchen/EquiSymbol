"""Keep the photographs outside the model after one capture per report."""

from __future__ import annotations

import sys
from time import perf_counter
from equisymbol.paired_stream import parts
from research.visual_desk.nhc import checked, sha, dump
from . import base as b


def main(protocol, prior):
    assert protocol == b.PLAN and prior == b.APPS
    b.cpu()
    start = perf_counter()
    bind = b.bindings()
    rows = b.roster()
    reader, cold = b.restore()
    destination = b.WORK / "reports"
    destination.mkdir(parents=True, exist_ok=False)
    book = []
    passes = []
    for i in range(13):
        a = rows[2 * i]
        c = rows[2 * i + 1]
        assert a[2] == c[2] and a[3] != c[3]
        folder = destination / str(i + 1)
        folder.mkdir()
        entries, secs = b.packets(reader, a[2], [a[3], c[3]], folder)
        book.append(
            dict(
                index=i + 1,
                picture=a[0]["page"],
                page_bytes=len(a[2]),
                creation=secs,
                files=entries,
            )
        )

    def materials(j):
        row, _, page, question = rows[j]
        pair = book[j // 2]
        folder = destination / str(pair["index"])
        p, q = (
            checked(folder / item["file"], item["sha"])
            for item in (pair["files"][0], pair["files"][j % 2 + 1])
        )
        return dict(
            picture=(page, question),
            paired=(p, q),
            raw=(parts(p)[0], parts(q)[1]),
            reading=(parts(p)[1], parts(q)[1]),
        )

    # Reverse the order of the two routes on the second pass. Complete a
    # route on every question, including both questions on every report.
    for sweep, routes in enumerate(
        (("picture", "paired"), ("paired", "picture"), ("raw", "reading"))
    ):
        for route in routes:
            if sweep != 1:
                (destination / route).mkdir()
            trials = []
            for j, (row, meta, page, question) in enumerate(rows):
                trial = materials(j)[route]
                reply, record = b.ask(reader, trial)
                if reply is not None and (sweep == 0 or sweep == 2):
                    folder = reply.save(destination / route / row["id"])
                    record["saved"] = sha(folder / "record.json")
                trials.append(
                    dict(id=row["id"], inputs=list(map(sha, trial)), **record)
                )
            passes.append(dict(route=route, run=sweep, rows=trials))
            print(
                route,
                sweep,
                len(trials),
                sum(t["failed"] is not None for t in trials),
                round(sum(t["seconds"] for t in trials), 3),
                flush=True,
            )
    ledger = dump(b.INDEX, dict(pages=book, passes=passes))
    b.verify(bind)
    b.close(
        "replay",
        dict(
            **bind,
            records=ledger,
            restore=cold,
            creation=sum(x["creation"] for x in book),
            reports=len(book),
            attempts=sum(len(s["rows"]) for s in passes),
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
