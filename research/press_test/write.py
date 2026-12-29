"""Independent comparison through the standard 8B application. Both inputs use vision."""

import json
import sys
from time import perf_counter
import torch

from equisymbol import language
from research.ink_span import study as power
from . import study as s, native
from .study import c

NAME = "ink"
FORMS = ("serif", "jpeg")
CORE = [
    "equisymbol/" + p + ".py"
    for p in (
        "language",
        "ilm_memory",
        "study_reader",
        "reading_recipes",
        "glyph_page",
        "visual_dialogue/reading",
        "visual_dialogue/reading_edition",
        "visual_dialogue/surface",
        "visual_dialogue/response",
    )
]
LIMIT = 96
BUDGET = 1280


def acquire(row, question, form, name, images, engine):
    tic = perf_counter()
    raw = s.take(images, row["media"][form])
    prompt = c.COPY["zh"] + question["q"]
    try:
        query = engine.see(prompt)
        page = engine.see(raw)
        framed = perf_counter()
        item = engine.ask(query, page=page, arm=NAME, budget=BUDGET, limit=LIMIT)
        torch.cuda.synchronize()
    except ValueError as exc:
        last = perf_counter()
        stamp = locals().get("framed", last)
        return dict(
            id=row["id"],
            question=question["id"],
            route=name,
            form=form,
            status="reject",
            stop="reject",
            error=str(exc),
            frame=stamp - tic,
            seconds=last - stamp,
            hashes={},
            text=None,
            complete=False,
            answer_boxes=[],
        ), {}
    end = perf_counter()
    report = item.report
    record = report["answer"]
    assert report["path"] == "vision" and item.stop == record["stop"]
    assert report["writer"] == NAME and report["page_budget"] == BUDGET
    assert record["valid"] == (
        record["text"] is not None and item.stop in ("stop", "close")
    )
    files = dict(item.files)
    files["reading.json"] = json.dumps(
        report, ensure_ascii=False, allow_nan=False, sort_keys=True
    ).encode()
    return dict(
        id=row["id"],
        question=question["id"],
        form=form,
        route=name,
        frame=framed - tic,
        seconds=end - framed,
        status="complete" if record["valid"] else "unfinished",
        stop=item.stop,
        text=record["text"],
        readback=item.text,
        complete=record["valid"],
        hashes=report["files"],
        answer_boxes=report["boxes"],
    ), files


def main(pin):
    t, b = s.begin(
        "write",
        s.R / "write.py",
        s.R / "native.py",
        s.path("reservation"),
        s.path("native"),
        *CORE,
        gpu=True,
    )
    old = s.read("native", pin)
    for name in old["files"]:
        s.checked(old, name)
    data, items = s.inputs(old["reservation"])
    assert not torch.cuda.is_initialized()
    origin = power.energy()
    tic = perf_counter()
    with language.open_model() as model:
        start = perf_counter()
        about = model.about
        files, log = native.predict(NAME, data, items, model, FORMS, acquire)
        loaded = model.about
        assert loaded["parameters"] == about["parameters"]
        board = power.measure(origin)
        assert board["allocated"] <= 23.5 * (1 << 30) and board["reserved"] <= 23.5 * (
            1 << 30
        )
    s.done(
        "write",
        t,
        b,
        native=pin,
        reservation=old["reservation"],
        run=log,
        forms=FORMS,
        limit=LIMIT,
        budget=BUDGET,
        load=start - tic,
        board=board,
        files=files,
        about=loaded,
        initial_components=about["components"],
        prompt=c.COPY["zh"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
