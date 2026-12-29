"""Evaluate the small readers through their normal public APIs with no answer access."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from equisymbol import leaf
from equisymbol.reading_on import quote
from research.reading_navigation import study as n
from . import study as s
from .study import c


CODE = [
    "equisymbol/" + p + ".py"
    for p in (
        "reading_on/quote",
        "reading_on/routes",
        "reading_on/pigment",
        "reading_on/navigation",
        "reading_on/lens",
        "reading_on/canvas",
        "leaf/__init__",
        "leaf/release",
        "visible_reply",
        "ink_span/answer",
        "ink_span/camera",
        "ink_span/surface",
        "visual_dialogue/print_run",
    )
]
FORMS = dict(transfer=("typed", *s.PHOTOS), navigate=s.MODES)


def product(answer, route):
    report = answer.report
    fields = answer.files
    if route == "navigate":
        return dict(
            status=report["status"],
            boxes=report["boxes"],
            source=report["fields"]["source"]["boxes"],
            interval=report["location"]["answer"],
            complete=report["stop"] == "interval",
            stop=report["stop"],
            text=report.get("copy"),
            answer_boxes=report["positions"],
            flight=report["fields"]["source"]["form"],
            hashes=report["hashes"],
        ), fields
    assert route == "transfer"
    result = report["decision"]
    return dict(
        status=report["status"],
        boxes=report["boxes"],
        source=result["passage"],
        interval=result["span"],
        complete=result["status"] == "complete",
        stop=result["status"],
        text=None,
        answer_boxes=result["places"],
        flight=report["execution"]["route"],
        hashes=report["hashes"],
    ), fields


def read_one(route, reader, image, ask):
    if route == "navigate":
        return reader.read(image, ask)
    return reader.read(image, ask, fixed=True)


def acquire(row, question, form, route, images, reader):
    start = perf_counter()
    passage = s.payload(images, row, form)
    ready = perf_counter()
    head = dict(
        id=row["id"],
        question=question["id"],
        route=route,
        form=form,
        frame=ready - start,
    )
    try:
        answer = read_one(route, reader, passage, question["q"])
    except ValueError as e:
        end = perf_counter()
        return dict(
            **head,
            status="rejected",
            error=str(e),
            seconds=end - ready,
            boxes=[],
            source=[],
            answer_boxes=[],
            interval=None,
            complete=False,
            stop="reject",
            text=None,
            flight=None,
            hashes={},
        ), {}
    end = perf_counter()
    report, files = product(answer, route)
    return dict(head, seconds=end - ready, **report), files


def emit(records, z, observed, value, files):
    # Keep original responses, including the entire report for each native call.
    manifest = {k: s.add(z, observed, raw) for k, raw in files.items()}
    assert all(manifest[name] == key for name, key in value["hashes"].items())
    for name in ("answer.eqg", "answer.png"):
        if value["complete"]:
            assert name in manifest
    records.append(dict(value, files=manifest))


def predict(name, data, items, writer, forms, acquire=acquire):
    presented = []
    cache = set()

    def generate(f):
        with s.archive(data, "media.zip") as images, ZipFile(f, "w") as out:
            for index, row in enumerate(items):
                for question in row["questions"]:
                    for form in forms:
                        emit(
                            presented,
                            out,
                            cache,
                            *acquire(row, question, form, name, images, writer),
                        )
                if index % 8 == 0:
                    print(name, index + 1, len(presented), flush=True)

    z = name + ".zip"
    log = name + ".gz"
    files = {z: c.install(s.W / z, generate), log: c.rows(s.W / log, presented)}
    assert len(presented) == len(items) * 2 * len(forms)
    counts = Counter((x["form"], x["status"]) for x in presented)
    return files, dict(
        calls=len(presented),
        statuses={
            form: {state: total for (k, state), total in counts.items() if k == form}
            for form in forms
        },
        entries=len(cache),
        seconds=sum(x["seconds"] for x in presented),
        framing=sum(x["frame"] for x in presented),
    )


@torch.inference_mode()
def main(pin, recount):
    t, b = s.begin(
        "native", s.path("reservation"), s.R / "native.py", n.path("recount"), *CODE
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    checked = n.read("recount", recount)
    assert checked["verified"]
    data, items = s.inputs(pin)
    modes = ["transfer"]
    if checked["decision"]["eligible"]:
        assert quote.AUDIT == recount
        modes.append("navigate")
    logs = {}
    files = {}
    for name in modes:
        tick = perf_counter()
        writer = leaf.restore("cpu", study=True) if name == "transfer" else quote.load()
        load = perf_counter() - tick
        tests, run = predict(name, data, items, writer, FORMS[name])
        logs[name] = dict(run, load=load, model=writer.stamp, forms=FORMS[name])
        files.update(tests)
        del writer
    assert not torch.cuda.is_initialized()
    s.done(
        "native",
        t,
        b,
        reservation=pin,
        comparison=recount,
        models=modes,
        runs=logs,
        calls=sum(z["calls"] for z in logs.values()),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
