"""Replay two ordered questions using held visuals, without opening their answers."""

from collections import Counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from time import perf_counter
import sys
import torch
from research.grid_crossing import emit as previous
from research.paired_type import emit as e
from . import reserve, printer, study as s
from .study import c

ZIP = "pictures.zip"
LOG = "sessions.jsonl.gz"


def total(n):
    assert 2 <= n <= 227
    return 34 * n


def pages(pin, rebuild=False):
    report = s.read("source", pin)
    docs = reserve.inputs(report)
    return docs, reserve.media(report, docs, rebuild)


def schedule(docs, table):
    names = previous.s.ALL
    for i, r in enumerate(docs):
        qs = list(map(e.clean, r["questions"]))
        yield ("type", False, i), (r, "type", "clean", e.clean(r["passage"]), qs)
        for j, view in enumerate(printer.VIEWS):
            source = table[i, view]
            for offset in range(len(names)):
                arm = names[(i + j + offset) % len(names)]
                yield (arm, False, i), (r, view, "typed", source, qs)
            if view.endswith("_original"):
                k = r["donor"]
                assert table[k, view] != source
                yield ("hands", True, k), (r, view, "typed", table[k, view], qs)


def bindings(pin, source):
    assert pin == s.FROZEN
    return [
        *previous.bindings(pin, s.ROSTER),
        *reserve.bindings(),
        s.R / "emit.py",
        c.check(s.path("source"), source),
    ]


def main(pin, source):
    t, b = s.begin("read", *bindings(pin, source), gpu=True)
    torch.set_float32_matmul_precision("highest")
    docs, table = pages(source)
    snap = previous.s.read("restore", pin)
    assert snap["source"] == s.ROSTER
    board = s.energy.energy()
    tic = perf_counter()
    replicas = previous.load(snap["training"])
    replicas["type"] = replicas["hands"].base
    sync = torch.cuda.synchronize
    sync()
    seconds = perf_counter() - tic
    names = set()
    counts = Counter()
    with ZipFile(s.W / ZIP, "x", allowZip64=True) as z:

        def add(payload, compact=False):
            key = c.digest(payload)
            if key not in names:
                z.writestr(
                    key, payload, compress_type=ZIP_DEFLATED if compact else ZIP_STORED
                )
                names.add(key)
            return key

        def output():
            for tag, row in schedule(docs, table):
                method, displaced, read = tag
                v = e.source.run_case(replicas[method], *row, add, sync)
                counts.update(v["stop"] for v in v["events"])
                counts["sessions"] += 1
                if counts["sessions"] % 64 == 0:
                    print(
                        "sessions",
                        counts["sessions"],
                        round(perf_counter() - tic, 1),
                        dict(counts),
                        flush=True,
                    )
                    assert (s.W / ZIP).stat().st_size < 9 << 30
                yield dict(v, method=method, displaced=displaced, read=read)

        ledger = c.rows(s.W / LOG, output())
    assert counts["sessions"] == total(len(docs))
    files = {LOG: ledger, ZIP: c.sha(s.W / ZIP)}
    assert sum(p.stat().st_size for p in s.W.glob("*")) < 10 << 30
    s.finish(
        "read",
        t,
        b,
        board=board,
        training=pin,
        source=source,
        files=files,
        load=seconds,
        blobs=len(names),
        traffic=counts,
        model=e.source.p.ROOT,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
