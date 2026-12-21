"""Observe the frozen writer directly. Input-only dependency on receipt pictures."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import sys
import cv2
import numpy as np
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import ink, reading, written_evidence as layer
from equisymbol.visual_dialogue import paper_view as pv
from radial.stream_folio import png
from research.follow_ink import generate, machine as m, project
from research.visual_dialogue import responses
from research.visual_quote import read as earlier
from research.paper_view import study as paper
from .study import ARMS, PROJECT, E, R, W, M, c, f, old, receipt, start
from .publish import seal

FILES = ("calls.jsonl.gz", "maps.f32", "answers.zip", "patches.zip")
SIZES = dict(paragraphs=878, scans=716)


def projections(record, device):
    if set(record["files"]) != set(ARMS):
        raise ValueError("Missing projections")
    return {
        k: layer.Projection.restore(
            W / "weights" / (k + ".safetensors"),
            record["files"][k],
            device,
            paired=k != "before",
        )
        for k in ARMS
    }


def requests(reader, phase):
    if phase == "paragraphs":
        for panel, docs in earlier.roster(old.receipt("fit", PROJECT)).items():
            for i, doc in enumerate(docs):
                page = project.picture_page(doc, False).image
                carrier = reader.ingest(reading.png(page), page=True)
                source = ink.visual_hash(page)
                for q in doc["questions"]:
                    picture = project.picture_question(doc, q, False).image
                    ask = reader.ingest(reading.png(picture))
                    yield (
                        dict(
                            panel=panel,
                            lang=doc["lang"],
                            i=i,
                            id=q["id"],
                            key=doc["key"],
                            question=ink.visual_hash(picture),
                            source=source,
                        ),
                        ask,
                        carrier,
                        None,
                    )
    elif phase == "scans":
        for i, (spec, raw) in enumerate(paper.originals()):
            sheet = pv.view(reader, raw, adaptive=False, budget=768)
            if sheet.field.selected or sheet.source != spec["blob"]:
                raise ValueError("Expected full photograph")
            for name, q in paper.QUESTIONS.items():
                yield (
                    dict(
                        panel="scans",
                        lang="en",
                        i=i,
                        id=name,
                        key=spec["key"],
                        question=c.digest(q),
                        source=spec["blob"],
                    ),
                    q,
                    sheet.stream,
                    sheet,
                )
    else:
        raise ValueError("Unknown phase")


def save_plane(quote, sheet, images, seen):
    # A projected display and an original photograph may have different grids.
    full = quote.box if sheet is None else sheet.coordinates(quote.box)
    photo = quote.page if sheet is None else pv.decode(sheet.original)
    original = photo.crop(full)
    raw = png(original)
    pin = c.digest(raw)
    if pin not in seen:
        images.writestr(ZipInfo(pin + ".png"), raw)
        seen.add(pin)
    return dict(box=quote.box, mass=quote.mass, full=full, size=photo.size, png=pin)


@torch.inference_mode()
def ask(reader, heads, question, page):
    with reader.model.lock:
        begin = m.now()
        with layer.Trace().listen(reader.model.trunk) as trace:
            reply = reader.read(question, page=page, limit=f.LIMIT)
        stop = m.now()
        observed = trace.collect(reply)
        photo = reply.turn.page.picture()
        spans = observed.match(heads, photo, reply.trail)
        end = m.now()
        return (
            reply,
            spans,
            dict(
                writer_s=stop - begin,
                align_s=end - stop,
                ids=c.digest(np.asarray(trace.ids.cpu(), dtype="<i4").tobytes()),
                tokens=len(trace.ids),
            ),
        )


def store(row, reply, spans, sheet, fd, images, seen):
    tr = reply.trail
    if tr is None or (
        sheet is None
        and (
            row["source"] != tr.rgb
            or row["question"] != ink.visual_hash(reply.turn.question.picture())
        )
    ):
        raise ValueError("Original image lost")
    if sheet is not None and (
        row["question"] != c.digest(reply.turn.question.spelling())
        or sheet.positions != tr.weights.shape[1]
    ):
        raise ValueError("Wrong receipt request")
    summary = {}
    for name, quote in spans.items():
        if quote is None:
            summary[name] = None
        else:
            summary[name] = dict(
                **save_plane(quote, sheet, images, seen),
                matrix=generate.record(fd, quote.weights.reshape(1, -1)),
            )
    return dict(
        **row,
        limit=f.LIMIT,
        visual=tr.rgb,
        grid=tr.grid,
        size=tr.size,
        trace=tr.digest,
        regions=summary,
    )


def emit(reader, folder, heads, phase):
    rows = []
    packets = set()
    patches = set()
    counter = Counter()
    first = m.now()
    with (folder / FILES[1]).open("xb") as fd, ZipFile(
        folder / FILES[2], "x"
    ) as z, ZipFile(folder / FILES[3], "x") as images:
        for meta, q, source, sheet in requests(reader, phase):
            result, spans, clock = ask(reader, heads, q, source)
            item = store(meta, result, spans, sheet, fd, images, patches)
            answer = result.turn.result.answer
            rows.append(dict(**item, **clock, **responses.archive(z, packets, answer)))
            counter["decisions"] += len(answer.feedback)
            counter["complete"] += int(result.complete)
            if len(rows) % 32 == 0:
                print(phase, len(rows), round(m.now() - first, 2), flush=True)
    if len(rows) != SIZES[phase]:
        raise ArithmeticError("Bad roster length")
    c.rows(folder / FILES[0], rows)
    return dict(
        counts=dict(
            questions=len(rows), packets=len(packets), patches=len(patches), **counter
        ),
        wall_s=m.now() - first,
        files={k: c.sha(folder / k) for k in FILES},
    )


def run(phase, fit_pin, desk_pin):
    if phase not in SIZES:
        raise ValueError("Wrong phase")
    tick = start(phase, 20)
    fit = receipt("fit", fit_pin)
    c.verify(paper.DESIGN)
    access = c.BASE / "reader-access" / "page.json"
    model = c.read(access, desk_pin)
    c.verify(model["bindings"])
    if model["model"] != "page" or model["acceleration"] != "replay":
        raise ValueError("Not the tested configuration")
    dest = W / phase
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    files = [
        R / "emit.py",
        E / "fit.json",
        access,
        *paper.DESIGN,
        paper.R / "study.py",
        old.E / "fit.json",
        old.R / "read.py",
        f.R / "generate.py",
        c.R / "responses.py",
        *model["bindings"],
        *sorted(M.glob("*.py")),
    ]
    expected = c.pins(files)
    with TemporaryDirectory(dir=W) as tmp:
        folder = Path(tmp) / phase
        folder.mkdir()
        b = perf_counter()  # The reader acquires CUDA before the first synchronization.
        first = m.sample(0)
        with api.open_reader(model="page", device="0", replay=True) as reader:
            info = reader.model.about
            if (
                info["adapter"] != model["about"]["adapter"]
                or info["parameters"] != model["about"]["parameters"]
            ):
                raise ValueError("Writer changed")
            heads = projections(fit, reader.model.trunk.device)
            loaded = m.now() - b
            start_energy = m.sample(0)
            result = emit(reader, folder, heads, phase)
            last = m.sample(0)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("GPU limit")
        c.verify(expected)
        folder.rename(dest)
    seal(
        phase,
        tick,
        files,
        phase=phase,
        fit=fit_pin,
        release=desk_pin,
        reader=info,
        meters=[first, start_energy, last],
        peak=peak,
        load_s=loaded,
        inference_j=m.consumed(start_energy, last),
        **result,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
