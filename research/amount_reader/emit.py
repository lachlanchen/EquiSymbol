"""Produce the two disjoint fixed-form and general-model releases before scoring."""

from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo

import cv2
import torch

from equisymbol import sightline as app
from equisymbol.visual_dialogue import ink, layout, receipts, open_sheet
from radial.stream_folio import Folio, Glyph
from research import stream_runtime
from research.follow_ink import machine
from research.reading_field import fetch, study as rf
from research.visual_dialogue import responses

from . import study as s, fit
from .study import c

METHODS = {"small": receipts.CONDITIONS, "general": ("form", "questions")}
CAPS = {"form": 96, "questions": 64}
VIEW = "full2560"


def inputs(name, src, fit_pins):
    b = c.pins(
        [
            s.R / "fit.py",
            "equisymbol/visible_reply.py",
            "equisymbol/read_amounts.py",
            *[
                c.M / (n + ".py")
                for n in "ink receipts occupancy amount_lens runtime exchange reading".split()
            ],
            "research/stream_runtime.py",
            "research/follow_ink/machine.py",
        ]
    )
    pins = {}
    if name == "small":
        for name0, pin in zip(fit.CONFIG, fit_pins, strict=True):
            record, more = fit.checked(name0, pin, src)
            pins[name0] = record["weights"]
            b.update(more)
    elif name == "general" and not fit_pins:
        b.update(rf.bind())
        b.update(
            c.pins(
                [
                    fetch.PATH,
                    "equisymbol/sightline.py",
                    *[
                        c.M / (n + ".py")
                        for n in "open_sheet sightline sightline_session surface layout intake session mixed foveal print_page printed_question perception reading_field prompt network".split()
                    ],
                ]
            )
        )
    else:
        raise ValueError("Unexpected job")
    return pins, b


def warmup(groups):
    for row, raw in zip(groups["train"], s.pixels("train"), strict=True):
        if row["included"]:
            assert row["source"] == c.digest(raw)
            return raw
    raise ValueError("No training page")


def requests(name):
    return (s.FORM,) if name == "form" else s.QUESTIONS


def questions(reader, page, method):
    # The complete picture is already available. No need to crop or re-typeset it.
    source = layout.Page(Glyph.from_image(page), Folio(()), ())
    if method == "form":
        turns = [
            reader.read(
                s.FORM, page=source, mode=VIEW, document=False, limit=CAPS[method]
            )
        ]
        prompt = None
    else:
        with open_sheet.open_page(reader, source, mode=VIEW) as snapshot:
            turns = [snapshot.ask(q, document=True) for q in s.QUESTIONS]
            prompt = asdict(snapshot.storage)
    return turns, prompt


def measure(reader, raw, method):
    torch.cuda.synchronize()
    start = perf_counter()
    page = ink.photo(raw)
    decoded = perf_counter()
    if method in CAPS:
        product = questions(reader, page, method)
    else:
        product = reader.page(page)
    torch.cuda.synchronize()
    end = perf_counter()
    # Archive, verify source identity and copy the ledger after synchronisation.
    return (dict(seconds=end - start, decode_s=decoded - start), product, page)


def record(writer, seen, method, observation):
    timing, product, page = observation
    row = dict(rgb=ink.visual_hash(page), **timing)
    if method in CAPS:
        turns, note = product
        stored = []
        for q, w in zip(requests(method), turns, strict=True):
            if not (
                w.turn.lexical
                and w.turn.result.request == q
                and w.limit == CAPS[method]
                and w.mode == VIEW
                and len(w.grids) == 1
                and ink.visual_hash(w.turn.page.picture()) == row["rgb"]
            ):
                raise ValueError("Printed request changed")
            rec = responses.archive(writer, seen, w.answer)
            stored.append(
                dict(question=c.digest(q), grid=w.grids[0], limit=w.limit, **rec)
            )
        return row | dict(passages=stored, storage=note)
    for data in product.packets.values():
        h = c.digest(data)
        if h not in seen:
            writer.writestr(ZipInfo(h + ".eqg"), data)
            seen.add(h)
    return row | product.as_dict()


def occasion(k, methods):
    """Cyclic starting method per page. Each has its own decode and complete reply."""
    i = k % len(methods)
    return methods[i:] + methods[:i]


def visit(groups, reader_map, methods, output, archive):
    seen = set()
    records = []
    with ZipFile(archive, "x") as writer:
        for fold in s.FOLDS:
            for row, raw in zip(groups[fold], s.pixels(fold), strict=True):
                assert row["source"] == c.digest(raw)
                order = occasion(len(records), methods)
                measured = {
                    which: measure(reader_map[which], raw, which) for which in order
                }
                ledger = {
                    which: record(writer, seen, which, measured[which])
                    for which in methods
                }
                if any(r["rgb"] != row["rgb"] for r in ledger.values()):
                    raise ValueError("Photo changed")
                records.append(dict(**row, arms=ledger, order=order))
                del ledger, measured
                if len(records) == 1 or len(records) % 20 == 0:
                    print(
                        fold,
                        len(records),
                        len(seen),
                        *[
                            round(sum(x["arms"][which]["seconds"] for x in records), 3)
                            for which in methods
                        ],
                        flush=True,
                    )
    assert len(records) == 200
    return dict(
        records=c.rows(output, records),
        packets=c.sha(archive),
        members=len(seen),
        count=len(records),
        total_s={k: sum(r["arms"][k]["seconds"] for r in records) for k in methods},
    )


@contextmanager
def opened(name, pins):
    clock = perf_counter()
    if name == "general":
        with app.opened("0") as reader:
            who = {v: reader for v in METHODS[name]}
            torch.cuda.synchronize()
            result = dict(load_s=perf_counter() - clock, about=reader.about)
            yield who, result
        return
    with stream_runtime.job(0.94) as job:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.mha.set_fastpath_enabled(False)
        devices = {}
        notes = {}
        for method in METHODS[name]:
            phase = perf_counter()
            v = receipts.Reader.load(
                s.WEIGHTS, device=job.device, condition=method, expected=pins
            )
            torch.cuda.synchronize()
            notes[method] = dict(
                load_s=perf_counter() - phase, parameters=v.parameters, pins=v.pins
            )
            devices[method] = v
        result = dict(load_s=perf_counter() - clock, about=notes)
        yield devices, result


def initialise(readers, raw):
    results = {}
    for method, model in readers.items():
        clock = perf_counter()
        if method not in CAPS:
            model.capture(ink.photo(raw))
        elapsed, _, _ = measure(model, raw, method)
        results[method] = dict(warm_s=perf_counter() - clock, **elapsed)
    return results


def files(name):
    return s.W / (name + ".jsonl.gz"), s.W / (name + ".zip")


def main(name, source, *fitted):
    stage = "emit-" + name
    start, b = s.begin(stage, True)
    cv2.setNumThreads(1)
    groups, more = s.groups("source", source)
    pins, dependencies = inputs(name, source, fitted)
    output, archive = files(name)
    if output.exists() or archive.exists():
        raise FileExistsError("Previous emission")
    with opened(name, pins) as (models, meta):
        warm = initialise(models, warmup(groups))
        torch.cuda.synchronize()
        a = machine.sample(0)
        released = visit(groups, models, METHODS[name], output, archive)
        torch.cuda.synchronize()
        z = machine.sample(0)
        resources = dict(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            name=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
    s.finish(
        stage,
        start,
        b | more | dependencies,
        source=source,
        fit_pins=list(fitted),
        warmup=warm,
        methods=METHODS[name],
        load=meta,
        gpu=resources,
        energy=[a, z],
        board_j=machine.consumed(a, z),
        **released,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
