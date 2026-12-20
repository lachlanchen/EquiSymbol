"""Lock every free answer from a visual selection before checking the source value."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile

import cv2
import torch

from equisymbol.visual_dialogue import surface, layout, runtime, ink, reading as r
from research.consultation import read as old
from research.illustrated_order import choose as histories
from research.visual_dialogue import responses, device
from .fit import FIT, WEIGHTS, authenticated
from .prepare import W, R, E, c, glance, volume

OLD = "f53911fc4223fb94c5cc7ff5756a4a37a27ba5a53a7e8c184c5fe7ade914c8fa"
HISTORY = "9ec68abd2d99602e47f560cda8f7e05cee842ba2078f1cce3e9b505ea6ceb3bd"
DEST = E / "freeze.json"
LOCAL = W / "answers"
COUNT = (
    "How many historical glyph drawings of {character} are visible in the entry? Only give the total as a decimal integer.",
    "词条里画出了几幅‘{character}’的历代字形？只用阿拉伯数字回答总数。",
)


def inputs(fit):
    calibration = authenticated(fit)
    base = old.closed(old.FINAL, OLD)
    archive = old.closed(old.OPEN, base["bindings"][str(old.OPEN)])
    parents, delta = old.dependencies(base["source"], base["previous"])
    if parents != archive["bindings"]:
        raise ValueError("Unexpected previous teacher")
    files = {
        **parents,
        **calibration["bindings"],
        **c.pins([R / "collect.py", R / "fit.py", histories.R / "choose.py"]),
        str(old.FINAL): OLD,
        str(histories.OUT): HISTORY,
        str(FIT): fit,
    }
    c.verify(files)
    return files, delta, calibration, base, archive


def count_prompt(row, i, j):
    k = (i + j) % 2
    text = COUNT[k].format(character=row["title"])
    if not ink.supported(text, serif=bool(j)):
        raise ValueError("Unprintable count request")
    return text, k


def illustration(book, row):
    page = book.lookup(row["title"])
    if page.group != row["family"]:
        raise ValueError("Wrong title")
    t, _ = volume.table(book, page)
    im = t.render()[0]
    assert ink.visual_hash(im) == row["images"]["clear"] and row["rows"] == [
        slot.ink.digest for slot in t.rows
    ]
    return t, im


def shifted(page, choice):
    rules = glance.detect(page)
    if not choice.scores:
        return choice
    return glance.select(page, rules, choice.scores, displace=1)


def operate(eye, model, record, question, which, page, archive, seen, limit, counter):
    info = dict(**record, question=ink.visual_hash(question.picture()), turns={})
    if page is None:
        return info
    info["source"] = ink.visual_hash(page)
    for mode, instruction in which.items():
        start = device.tick()
        if mode == "full":
            view = page
            where = None
        else:
            focus = eye.look(instruction.picture(), page)
            if mode == "shifted":
                focus = shifted(page, focus)
            view = focus.view
            where = focus.record()
        step = device.tick()
        reading = r.take(layout.read(model.detector, view))
        assert reading.picture().tobytes() == view.tobytes()
        ready = device.tick()
        ans = r.ask(model, question, page=reading, limit=limit)
        end = device.tick()
        counter[0] += 1
        if counter[0] % 32 == 0:
            print(record["task"], counter[0], round(end - counter[1], 2), flush=True)
        assert ans.lexical == (record["view"] == "typed")
        out = ans.result.answer
        info["turns"][mode] = dict(
            source=ink.visual_hash(view),
            select=where,
            fixation=ink.visual_hash(instruction.picture())
            if instruction is not None
            else None,
            select_s=step - start,
            layout_s=ready - step,
            write_s=end - ready,
            prompt_positions=ans.result.prompt_positions,
            answer=dict(responses.archive(archive, seen, out), limit=limit),
        )
    return info


def delivered(sources, archive):
    folder = old.s.W / "openings"
    labels = c.consume(folder / "log.jsonl.gz", archive["files"]["log.jsonl.gz"])
    entries = {}
    for (row, q, key), op in zip(old.requests(sources), labels, strict=True):
        assert all(op[i] == key[i] for i in key)
        entries[row["rank"], key["index"], key["view"]] = op
    if len(entries) != 512:
        raise ValueError("Missing original opening")
    return entries


def read_fields(eye, model, assets, archive, seen, sources, entries, counter):
    for row, q, key in old.requests(sources):
        rank, index, view = key["rank"], key["index"], key["view"]
        op = entries[rank, index, view]
        ev = op["evidence"]
        sheet = None
        if ev["status"] == "opened":
            full = old.restore(assets, {f: ev["files"]["entry/" + f] for f in r.PAGE})
            sheet = full.picture()
            assert ink.visual_hash(sheet) == ev["sheet"]
        question = old.restore(assets, op["question"])
        assert ink.visual_hash(question.picture()) == ev["question"]
        other = old.restore(assets, entries[rank, 1 - index, view]["question"])
        yield operate(
            eye,
            model,
            dict(task="field", **key),
            question,
            dict(focus=question, other=other),
            sheet,
            archive,
            seen,
            old.COUNT,
            counter,
        )


def count(eye, model, archive, seen, others, counter):
    with volume.library() as book:
        for i, row in enumerate(others):
            _, page = illustration(book, row)
            for j, view in enumerate(old.V):
                text, k = count_prompt(row, i, j)
                picture = (
                    ink.snapshot(text, serif=True, damage=1 + i % 31) if j else None
                )
                q = r.take(layout.read(model.detector, picture) if j else text)
                if picture is not None:
                    assert ink.visual_hash(q.picture()) == ink.visual_hash(picture)
                record = dict(
                    task="count", rank=row["rank"], index=j, view=view, lang=k
                )
                yield operate(
                    eye,
                    model,
                    record,
                    q,
                    dict(focus=q, full=None, shifted=q),
                    page,
                    archive,
                    seen,
                    32,
                    counter,
                )


def run(fit):
    clock = c.start()
    cv2.setNumThreads(1)
    if DEST.exists() or LOCAL.exists():
        raise FileExistsError(DEST)
    files, delta, cal, base, stored = inputs(fit)
    assert old.V == ("typed", "picture")
    sources = old.s.source(base["source"])
    others = histories.inputs(HISTORY)
    entries = delivered(sources, stored)
    original = old.s.W / "openings" / "assets.zip"
    with TemporaryDirectory(dir=W) as tmp:
        temp = Path(tmp) / "data"
        temp.mkdir()
        with device.job(0.76) as job:
            assert tuple(job.gpus) == (0,)
            start = device.tick()
            initial = device.energy(job.gpus)
            surface.partner()
            model = runtime.load("predict", device=job.device, expected=delta)
            eye = glance.Reader.load(WEIGHTS, cal["weights"])
            assert model.about == base["model"]["writer"]
            ready = device.tick()
            counter = [0, ready]
            seen = set()
            with ZipFile(temp / "replies.zip", "x") as archive, ZipFile(
                original
            ) as photos:
                log = list(
                    read_fields(
                        eye, model, photos, archive, seen, sources, entries, counter
                    )
                )
                log.extend(count(eye, model, archive, seen, others, counter))
            end = device.tick()
            final = device.energy(job.gpus)
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 << 30
            usage = dict(
                peak=peak,
                device=torch.cuda.get_device_name(),
                load_s=ready - start,
                operation_s=end - ready,
                initial=initial,
                final=final,
                joules=device.difference(initial, final),
            )
        assert len(log) == 768 and counter[0] == sum(len(x["turns"]) for x in log)
        c.rows(temp / "turns.jsonl.gz", log)
        pins = {p.name: c.sha(p) for p in temp.iterdir()}
        c.verify(files)
        temp.rename(LOCAL)
    report = dict(
        fit=fit,
        history=HISTORY,
        previous=OLD,
        bindings=files,
        files=pins,
        questions=len(log),
        calls=counter[0],
        usage=usage,
        cost=c.cost(clock),
    )
    print("seal", c.save(DEST, report), counter[0], usage["operation_s"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
