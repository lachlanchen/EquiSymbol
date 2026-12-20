"""Open entries from question pixels first, then run one shared conversational writer.

No reference value file is used here. The correct and exchanged controls see
a whole image, just as in the independent command-line implementation.
"""

from __future__ import annotations
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import cv2
import torch

from equisymbol.visual_dialogue import (
    consult,
    reading as r,
    surface,
    volume,
    reference,
    verified,
    runtime,
    ink,
)
from research.visual_dialogue import common as c, device, responses
from research.visual_input.projection import INPUTS, FILES
from research.train_stream_corpus import energy
from research.stream_runtime import job

from . import choose as s

MODES = ("alone", "opened", "supplied", "exchanged")
V = s.PRESENTATIONS
OPEN = s.E / "openings.json"
FINAL = s.E / "free.json"
COUNT = 64
CODES = (
    "consult",
    "network",
    "columns",
    "subject",
    "fovea",
    "focus",
    "verified",
    "verify_name",
    "library",
    "reference",
    "reference_book",
    "shape_names",
    "volume",
)


def dependencies(source, freeze):
    raw = c.closed("freeze.json", freeze)
    card = c.closed("replies/predict.json", raw["arms"]["predict"])
    files = {
        **c.pins(
            [
                s.R / "read.py",
                *INPUTS,
                *[c.M / n for n in FILES],
                *[c.M / (n + ".py") for n in CODES],
                c.R / "responses.py",
                reference.RECEIPT,
            ]
        ),
        **s.pins(),
        str(s.SOURCE): source,
        str(c.E / "freeze.json"): freeze,
        str(verified.RELEASE): verified.DECISION,
        str(c.E / "replies/predict.json"): raw["arms"]["predict"],
        str(r.layout.WEIGHT): r.layout.CHECKSUM,
    }
    c.verify(files)
    return files, card["delta"]


def requests(panel):
    for row in panel:
        for j, q in enumerate(row["questions"]):
            for view in V:
                yield row, q, dict(rank=row["rank"], index=j, view=view)


def stored(data, z, seen):
    files = {}
    for k, blob in data.items():
        h = c.digest(blob)
        if h not in seen:
            z.writestr(h, blob, compress_type=ZIP_DEFLATED, compresslevel=1)
            seen.add(h)
        files[k] = h
    return files


def fetch(z, name):
    value = z.read(name)
    if c.digest(value) != name:
        raise ValueError("Damaged packet")
    return value


def restore(z, files):
    return r.restore({k: fetch(z, h) for k, h in files.items()})


def named_table(book, x):
    page = book.lookup(x["title"])
    if page.group != x["family"]:
        raise ValueError("Entry changed")
    table, _ = volume.table(book, page)
    if [t.ink.digest for t in table.rows] != x["rows"] or ink.visual_hash(
        table.render()[0]
    ) != x["sheet"]:
        raise ValueError("The book page changed")
    return table


def base_input(q, k):
    return q["text"] if k == "typed" else r.png(s.photograph(q))


def find(reader, panel, folder):
    rows = []
    seen = set()
    start = device.tick()
    with ZipFile(folder / "assets.zip", "x") as z:
        for row, q, key in requests(panel):
            item = reader.find(base_input(q, key["view"]))
            question = item.question
            if key["view"] == "picture":
                assert (
                    item.question.page
                    and ink.visual_hash(item.question.picture()) == q["image"]
                )
            else:
                assert question == r.take(q["text"])
            assert question == r.restore(question.assets())
            evidence, assets = item.export()
            lead = consult.Carrier.make(
                consult.lexicon(), item.title.raw.strip_labels()
            )
            evidence["files"]["heading-marks.eqg"] = c.digest(lead.payload)
            assets["heading-marks.eqg"] = lead.payload
            assert stored(assets, z, seen) == evidence["files"]
            rows.append(
                dict(
                    **key,
                    question=stored(question.assets(), z, seen),
                    evidence=evidence,
                )
            )
            if len(rows) % 32 == 0 or len(rows) == 1:
                print("address", len(rows), round(device.tick() - start, 3), flush=True)
    return rows


def controls(book, row, by, z, opening, model):
    selected = opening["evidence"]
    sources = {"alone": None}
    if selected["status"] == "opened":
        full = restore(z, {f: selected["files"]["entry/" + f] for f in r.PAGE})
        if ink.visual_hash(full.picture()) != selected["sheet"]:
            raise ValueError("Wrong source layer")
        sources["opened"] = full
    for label, x in [("supplied", row), ("exchanged", by[row["donor"]])]:
        table = named_table(book, x)
        sources[label] = consult.print_page(table, model.detector)[0]
    return sources


def free(model, panel, folder, prior):
    records = []
    seen = set()
    sources = s.W / "openings"
    fixed = c.consume(sources / "log.jsonl.gz", prior["files"]["log.jsonl.gz"])
    by = {x["rank"]: x for x in panel}
    start = device.tick()
    with ZipFile(sources / "assets.zip") as z, ZipFile(
        folder / "answers.zip", "x"
    ) as archive, volume.library() as book:
        for (row, q, key), op in zip(requests(panel), fixed, strict=True):
            assert all(key[n] == op[n] for n in key)
            question = restore(z, op["question"])
            assert (
                question == r.take(q["text"])
                if key["view"] == "typed"
                else ink.visual_hash(question.picture()) == q["image"]
            )
            pages = controls(book, row, by, z, op, model)
            turns = {}
            for name in MODES:
                if name not in pages:
                    assert name == "opened" and op["evidence"]["status"] != "opened"
                    turns[name] = None
                    continue
                sheet = pages[name]
                if (
                    name == "supplied"
                    and "opened" in pages
                    and pages["opened"] == sheet
                ):
                    turns[name] = dict(turns["opened"], reuse=True)
                    continue
                begin = device.tick()
                answer = r.ask(model, question, page=sheet, limit=COUNT)
                end = device.tick()
                assert answer.lexical == (key["view"] == "typed")
                out = answer.result.answer
                turns[name] = dict(
                    source=None if sheet is None else ink.visual_hash(sheet.picture()),
                    prompt_positions=answer.result.prompt_positions,
                    answer=dict(responses.archive(archive, seen, out), limit=COUNT),
                    elapsed=end - begin,
                    reuse=False,
                )
            records.append(dict(**key, turns=turns))
            if len(records) % 16 == 0 or len(records) == 1:
                print(
                    "answer", len(records), round(device.tick() - start, 3), flush=True
                )
    return records


def closed(path, pin):
    record = c.read(path, pin)
    c.verify(record["bindings"])
    where = s.W / path.stem
    for key, h in record["files"].items():
        c.check(where / key, h)
    return record


def run(task, pin, freeze=None):
    clock = c.start()
    cv2.setNumThreads(1)
    if task == "find" and freeze:
        source = pin
        prior = None
        dest = OPEN
    elif task == "free" and not freeze:
        prior = closed(OPEN, pin)
        source, freeze = prior["source"], prior["previous"]
        dest = FINAL
    else:
        raise ValueError("Choose one registered phase")
    folder = s.W / dest.stem
    if folder.exists() or dest.exists():
        raise FileExistsError(dest)
    panel = s.source(source)
    files, expected = dependencies(source, freeze)
    if prior:
        assert files == prior["bindings"]
        files[str(OPEN)] = pin
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp) / "data"
        work.mkdir()
        with job(0.78) as owner:
            assert tuple(owner.gpus) == (0,)
            start = device.tick()
            initial = energy(owner.gpus)
            model = runtime.load("predict", device=owner.device, expected=expected)
            surface.partner()
            if not prior:
                with consult.Books(model) as reader:
                    info = reader.about
                    ready = device.tick()
                    rows = find(reader, panel, work)
            else:
                info = prior["model"]
                assert info["writer"] == model.about
                ready = device.tick()
                rows = free(model, panel, work, prior)
            done = device.tick()
            final = energy(owner.gpus)
            gpu = dict(
                device=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated(),
                load_s=ready - start,
                operation_s=done - ready,
                initial=initial,
                final=final,
                whole_board_j=device.difference(initial, final),
            )
            assert gpu["peak"] <= 19 << 30
        assert len(rows) == 4 * len(panel)
        c.rows(work / "log.jsonl.gz", rows)
        hashes = {p.name: c.sha(p) for p in work.iterdir()}
        c.verify(files)
        work.rename(folder)
    data = dict(
        source=source,
        previous=freeze,
        model=info,
        bindings=files,
        files=hashes,
        requests=len(rows),
        gpu=gpu,
        cost=c.cost(clock),
    )
    if prior:
        data["calls"] = Counter(
            k
            for case in rows
            for k, v in case["turns"].items()
            if v is not None and not v["reuse"]
        )
    print(task, c.save(dest, data), gpu["operation_s"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
