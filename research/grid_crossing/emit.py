"""Ordinary two-question sessions on intact and exchanged pages. No answer positions here."""

from collections import Counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from time import perf_counter
import sys
import torch
from research.paired_type import emit as e
from research.writing_hands import sheets, study as previous
from . import restore, reserve, study as s
from .study import c

ZIP = "pictures.zip"
LOG = "sessions.jsonl.gz"


def total(n):
    if not 258 <= n <= 384:
        raise ValueError("Expected previous and new passages together")
    return len(s.ALL) * (256 * 2 + 128 * 2 + (n - 256) * 4)


def pages(pin, rebuild=False):
    doc = s.read("source", pin)
    original = e.records(previous.ROSTER)
    table = sheets.read(previous.read("sheets", s.SHEETS), original, rebuild=rebuild)
    fresh = reserve.inputs(doc)
    table.update(reserve.media(doc, fresh, rebuild=rebuild))
    return original + fresh, table


def schedule(docs, table):
    with ZipFile(e.data.RAW) as photos:
        for j, face in enumerate((*e.VIEW, *sheets.STYLES)):
            new = face in sheets.STYLES
            for i, r in enumerate(docs):
                if not new and i >= 256:
                    continue
                if new and r["key"][:2] != "zh":
                    continue
                for swapped in (False, True) if i >= 256 else (False,):
                    idx = r["donor"] if swapped else i
                    if new:
                        source = table[idx, face]
                        assert not swapped or source != table[i, face]
                    else:
                        sha = r["media"][face]
                        source = photos.read(sha)
                        assert c.digest(source) == sha
                    for k in range(len(s.ALL)):
                        arm = s.ALL[(i + j + k + int(swapped)) % len(s.ALL)]
                        yield (
                            (arm, swapped, idx),
                            (
                                r,
                                face,
                                "typed",
                                source,
                                list(map(e.clean, r["questions"])),
                            ),
                        )


def load(weights, device="cuda:0", graphs=True):
    base = e.source.model.Reader.load(
        sha256=e.source.p.ROOT, root=e.source.ROOT, device=device, graphs=graphs
    )
    readers = {}
    for name in s.ALL:
        sensor = restore.load(name, weights, device)
        readers[name] = e.source.visual.Reader.load(
            device=device, shared=base, sensor=sensor
        )
        assert readers[name].base is base
    return readers


def bindings(pin, source):
    return [
        c.check(s.path("restore"), pin),
        s.R / "restore.py",
        s.R / "emit.py",
        *sheets.sources(),
        s.R / "reserve.py",
        c.check(s.path("source"), source),
        c.check(previous.path("sheets"), s.SHEETS),
        "equisymbol/third_coordinate.py",
        e.data.s.R / "reserve.py",
        e.source.s.R / "emit.py",
        *e.source.delivery.release(),
        c.check(e.source.ROOT / "reader.json", e.source.p.ROOT),
        *("equisymbol/" + name + ".py" for name in e.CHOICES),
        "radial/stream_folio.py",
    ]


def main(pin, source):
    t, b = s.begin("read", *bindings(pin, source), gpu=True)
    torch.set_float32_matmul_precision("highest")
    docs, table = pages(source)
    snap = s.read("restore", pin)
    assert snap["source"] == source
    board = s.energy.energy()
    tic = perf_counter()
    replicas = load(snap["training"])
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
