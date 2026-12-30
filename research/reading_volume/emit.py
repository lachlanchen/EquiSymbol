"""Inspect each article as a whole before any target comparison."""

from collections import Counter
from dataclasses import asdict
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import numpy as np
import torch

from equisymbol import continuous_page as engine
from research.paired_type import audit, study as eyes
from research.stream_camera import emit as surface

from . import study as s, reserve, print_pages as printout
from .study import c

MEASUREMENT = "f96f53aa9de5bf6795daa5624668410ad0359fdd6ab590fad44e0bfab988a4ea"
OPTICS = ("paired_type", "paired_capture", "visual_grid")
ADDED = (
    "sweep_attention",
    "continuous_page",
    "article",
    "paper_index",
    "paper_reader",
    "visual_terms",
    "paper_routes",
    "document_eye/pages",
    *OPTICS,
)
MODES = engine.MODES
RUNS = tuple(x + "-" + lang for x in s.ARMS for lang in s.LANG)


def dependencies(pin, camera):
    doc = s.read("render", pin)
    lenses = eyes.read("restore", camera)
    root = surface.ROOT
    return [
        s.R / "emit.py",
        s.R / "reserve.py",
        s.R / "print_pages.py",
        c.check(s.A / "measurement.md", MEASUREMENT),
        c.check(s.path("render"), pin),
        c.check(s.path("source"), doc["source"]),
        c.check(eyes.path("restore"), camera),
        *audit.files(lenses["training"]["table"]),
        c.check(root / "reader.json", engine.old.ROOT),
        c.check(root.parent / "scientific-reading/match.safetensors", engine.old.MATCH),
        surface.s.R / "emit.py",
        "radial/stream_folio.py",
        *("equisymbol/" + name + ".py" for name in (*surface.SOURCES, *ADDED)),
    ]


def setup(camera, arm, device):
    if arm not in s.ARMS:
        raise ValueError(arm)
    sensor = None
    if arm != "typed":
        archived = eyes.read("restore", camera)
        records = audit.claims(archived["training"]["table"])[1]
        sensor = audit.load(records[arm], device)
    return engine.Reader.load(device=device, graphs=device != "cpu", sensor=sensor)


def pages(doc, layout, z):
    assert layout["ordinal"] == doc["ordinal"] and layout["key"] == doc["key"]
    for record in layout["fields"]:
        if z is None:
            yield doc["body"][record["first"] : record["last"]]
        else:
            key = record["key"]
            raw = z.read(key)
            assert c.digest(raw) == key
            yield raw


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


def put(z):
    keys = set()

    def add(value, small=False):
        addr = c.digest(value)
        if addr not in keys:
            z.writestr(addr, value, compress_type=ZIP_DEFLATED if small else ZIP_STORED)
            keys.add(addr)
        return addr

    return add, keys


def page_packets(volume, add):
    for j, field in zip(volume.fields, volume.pages, strict=True):
        table = None
        if field.cuts is not None:
            table = add(np.asarray(field.cuts, dtype="<i4").tobytes(), True)
        yield dict(index=j, marks=surface.encoded(field.visual, add), cuts=table)


def send(result, add):
    reply = result.output
    physical, proposed = reply.packets()
    assert physical.ink == reply.source and proposed.ink == reply.visible
    return dict(
        stop="complete",
        page=result.field,
        boxes=reply.boxes,
        windows=result.windows,
        decision=asdict(result.action),
        ink=surface.encoded(reply.visible, add, display=True),
        source=surface.encoded(reply.source, add, display=True),
    )


def clock():
    torch.cuda.synchronize()
    return perf_counter()


def timed(volume, q, prior):
    start = clock()
    independent = volume.ask(q, prior)
    t = clock() - start
    return independent, t


def response(volume, row, displaced, add, extra):
    modes = ("sweep",) if displaced else MODES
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
            if extra == 0:
                for policy in ("sweep", "three"):
                    timed(volume, q, policy)
            for mode in ("sweep", "three")[:: (-1 if extra % 2 else 1)]:
                fresh[mode], tests[mode] = timed(volume, q, mode)
        tic = clock()
        call = volume.inquiry(q)
        located = clock() - tic
        output = {"sweep": call.read("sweep")}
        joint = clock() - tic
        for mode in modes[1:]:
            output[mode] = call.read(mode)
        finished = clock()
        for mode, check in fresh.items():
            actual = output[mode]
            assert (
                check.output == actual.output
                and check.action == actual.action
                and check.windows == actual.windows
            )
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
    t, b = s.begin(stage, *dependencies(pin, camera), gpu=True)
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
