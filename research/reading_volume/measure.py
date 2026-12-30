"""Record real-valued drift separately from agreement on the returned answer."""

from collections import Counter
from time import perf_counter
from zipfile import ZipFile
import sys
import math
import torch
from . import study as s, reserve, print_pages as printout, emit as original
from .emit import (
    page_packets,
    pages,
    clock,
    timed,
    send,
    setup,
    put,
    dependencies,
    open_inputs,
    engine,
    RUNS,
)
from .study import c

PROBE = "77f9c53dbc304662e519a58d38f7e82983b13eee146006025b9fd4e4d0c8a78c"
METHOD = "24922b970178b0b57ad2d37cad1ebbeedac5647f0c1a50f10a1e4e1590b38f44"
SCALARS = ("probability", "log_partition", "bank_mass")


def compare(output, other):
    a, b = output["decision"], other["decision"]
    if {**output, "decision": None} != {**other, "decision": None}:
        raise ArithmeticError("Different returned pixels or intervals")
    if {k: v for k, v in a.items() if k not in SCALARS} != {
        k: v for k, v in b.items() if k not in SCALARS
    }:
        raise ArithmeticError("Different reading decision")
    values = {k: [a[k], b[k]] for k in SCALARS}
    if any(not math.isfinite(x) for pair in values.values() for x in pair):
        raise ArithmeticError("Non-finite confidence")
    return values


def response(volume, row, displaced, add, extra):
    if extra is None or volume is None:
        return original.response(volume, row, displaced, add, None)
    assert not displaced
    q = row["text"]
    modes = ("sweep", "three")
    if extra == 0:
        for m in modes:
            timed(volume, q, m)
    # Same order as the original timed section; no archive write between calls.
    repeat = {m: timed(volume, q, m) for m in modes[:: (-1 if extra % 2 else 1)]}
    saved = original.response(volume, row, displaced, add, None)
    if "reason" in saved["report"]:
        raise ArithmeticError("The timed and common paths differ on availability")
    saved["report"]["timed"] = {m: t for m, (_, t) in repeat.items()}
    saved["report"]["replicas"] = {
        m: compare(saved["answers"][m], send(r, add)) for m, (r, _) in repeat.items()
    }
    return saved


def collect(reader, articles, layout, archive, add, log):
    training_clock = clock()
    for i, (row, record) in enumerate(zip(articles, layout, strict=True)):
        inputs = list(pages(row, record, archive))
        tic = clock()
        try:
            book = reader.open(inputs)
        except ValueError as exc:
            book = None
            missing = [dict(index=j, reason=str(exc)) for j in range(len(inputs))]
        else:
            missing = [dict(index=k, reason=v) for k, v in book.missing.items()]
        opened = clock() - tic
        transfers = [] if book is None else list(page_packets(book, add))
        after = clock()
        own = [
            response(book, q, False, add, i if j == 0 and i < 12 else None)
            for j, q in enumerate(row["questions"])
        ]
        displaced = articles[i - 1]
        assert displaced["partner"] == i
        other = [response(book, q, True, add, None) for q in displaced["questions"]]
        answers = own + other
        log.update(a["stop"] for q in answers for a in q["answers"].values())
        if (i + 1) % 4 == 0:
            print(
                "article",
                i + 1,
                "elapsed",
                round(perf_counter() - training_clock, 2),
                dict(log),
                flush=True,
            )
            assert sum(x.stat().st_size for x in s.W.glob("*")) < 22 << 30
        yield dict(
            language=row["language"],
            key=row["key"],
            index=i,
            opened=opened,
            transport=after - tic - opened,
            inputs=len(inputs),
            pages=transfers,
            missing=missing,
            records=answers,
        )
        del book, inputs, transfers, answers


def main(stage, pin, camera):
    if stage not in RUNS:
        raise ValueError("Unregistered volume")
    t, b = s.begin(
        stage,
        *dependencies(pin, camera),
        s.R / "measure.py",
        c.check(s.path("first-pass"), PROBE),
        c.check(s.A / "repeat.md", METHOD),
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    arm, lang = stage.split("-")
    released, docs, layout = open_inputs(pin, lang)
    board = s.energy.energy()
    t0 = clock()
    reader = setup(camera, arm, "cuda:0")
    loaded = clock() - t0
    ledger, media = stage + ".jsonl.gz", stage + ".zip"
    tally = Counter()
    with ZipFile(s.file(released, printout.IMAGES)) as images, ZipFile(
        s.W / media, "x", allowZip64=True
    ) as output:
        add, keys = put(output)
        records = collect(
            reader, docs, layout, None if arm == "typed" else images, add, tally
        )
        write = c.rows(s.W / ledger, records)
    assert sum(tally.values()) == reserve.COUNTS[lang][1] * 7
    assert sum(x.stat().st_size for x in s.W.glob("*")) < 22 << 30
    files = {ledger: write, media: c.sha(s.W / media)}
    s.finish(
        stage,
        t,
        b,
        board=board,
        files=files,
        model=engine.old.ROOT,
        roster=pin,
        camera=camera,
        arm=arm,
        language=lang,
        load=loaded,
        blobs=len(keys),
        counts=tally,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
