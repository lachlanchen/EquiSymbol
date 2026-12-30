"""The same complete competition on new documents with Uniform as the primary condition."""

import sys
from time import perf_counter
from dataclasses import asdict
from zipfile import ZipFile
from collections import Counter
import torch
from research.reading_volume.emit import (
    pages,
    setup,
    surface,
    ADDED,
    eyes,
    audit,
    MODES,
    engine,
    timed,
    send,
    page_packets,
    clock,
    put,
)
from research.reading_volume.measure import compare
from . import study as s, reserve, render as printout
from .study import c

RUNS = ("pair-en", "pair-zh")


def dependencies(pin, camera):
    doc = s.read("render", pin)
    lenses = eyes.read("restore", camera)
    root = surface.ROOT
    return [
        s.R / "emit.py",
        s.R / "reserve.py",
        s.R / "render.py",
        c.check(s.path("render"), pin),
        c.check(s.path("source"), doc["source"]),
        c.check(eyes.path("restore"), camera),
        *audit.files(lenses["training"]["table"]),
        c.check(root / "reader.json", engine.old.ROOT),
        c.check(c.HOME / "scientific-reading/match.safetensors", engine.old.MATCH),
        surface.s.R / "emit.py",
        "radial/stream_folio.py",
        *("equisymbol/" + name + ".py" for name in (*surface.SOURCES, *ADDED)),
    ]


def open_inputs(pin, lang):
    print_doc = s.read("render", pin)
    material = s.read("source", print_doc["source"])
    articles = reserve.read(material, lang)
    assert print_doc["images"][lang] > 0
    layout = [r for r in s.rows(print_doc, printout.MANIFEST) if r["language"] == lang]
    assert len(layout) == len(articles)
    for a, row in enumerate(articles):
        assert row["ordinal"] == a and articles[row["partner"]]["ordinal"] == (
            a + 1
        ) % len(layout)
    return print_doc, articles, layout


def response(volume, row, displaced, add, extra):
    modes = ("uniform", "sweep") if displaced else MODES
    proof = {}
    tests = {}
    trial = dict(
        position=row["position"], id=row["id"], question=row["key"], other=displaced
    )
    q = row["text"]
    fresh = {}
    try:
        if volume is None:
            raise ValueError("No readable document")
        if extra is not None:
            for m in ("match", "uniform") if extra == 0 else ():
                timed(volume, q, m)
            for m in ("match", "uniform")[:: (-1 if extra % 2 else 1)]:
                fresh[m], tests[m] = timed(volume, q, m)
        tic = clock()
        call = volume.inquiry(q)
        located = clock() - tic
        output = {modes[0]: call.read(modes[0])}
        joint = clock() - tic
        for mode in modes[1:]:
            output[mode] = call.read(mode)
        finished = clock()
        for mode in modes:
            proof[mode] = send(output[mode], add)
        focus = call.focus
        valid = list(range(len(volume.pages)))
        assert set(call.readings) == set(valid)
        saved = clock()
        info = dict(
            times=dict(
                index=located,
                read=joint,
                controls=finished - tic - joint,
                delivery=saved - finished,
            ),
            timed=tests,
            replicas={m: compare(proof[m], send(v, add)) for m, v in fresh.items()},
            query=surface.encoded(call.query.visual, add),
            length=focus.length.tolist(),
            starts=focus.starts.tolist(),
            weights=focus.weights.tolist(),
            readings=[asdict(call.readings[i]) for i in valid],
            match=call.match_at,
        )
    except ValueError as exc:
        info = dict(reason=str(exc))
        proof = {mode: dict(stop="unavailable") for mode in modes}
    return trial | dict(report=info, answers=proof)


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
            assert sum(x.stat().st_size for x in s.W.glob("*")) < 9 << 30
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
    assert sum(tally.values()) == reserve.COUNTS[lang][1] * 8
    assert sum(x.stat().st_size for x in s.W.glob("*")) < 9 << 30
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
