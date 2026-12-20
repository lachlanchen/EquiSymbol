"""Test three ways of opening a public illustrated page with identical writer weights."""

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from equisymbol.visual_dialogue import surface, subject, columns, library, prompt, ink
from research.visual_dialogue import common as c, device, responses
from research.visual_focus import replies as focus
from research.visual_library import capture as prev, ledger
from . import choose as d


ARMS = ("generated", "print", "expanded", "provided")
DEST = d.W / "emissions"
RECEIPT = d.E / "emissions.json"
SEAL = d.E / "freeze.json"
FILES = ("decisions.jsonl.gz", "packets.zip", "cost.jsonl.gz")


@dataclass(frozen=True)
class Given:
    text: str
    complete: bool = True


def bind(src, locator, base):
    if base != focus.d.MODEL:
        raise ValueError("Different page writer")
    files, model, prior = focus.pins(locator)
    srcdata = d.verify(src)
    files.update(srcdata["files"])
    files[str(d.SOURCES)] = src
    files.update(c.pins([d.ROOT / k for k in ("collect.py", "replay.py", "grade.py")]))
    c.verify(files)
    return files, model, prior, srcdata


def observe(eye, index, im):
    loc = eye.read(im, identify=False)

    def name(abc):
        if loc.crop is None:
            return loc
        reading = abc.read(im, loc.where.x, loc.where.y)
        return replace(loc, match=reading)

    return {key: name(abc) for key, abc in index.items()}


def load(q, photos):
    data = photos.read(q["png"] + ".png")
    if c.digest(data) != q["png"]:
        raise ValueError("Changed source")
    picture = ink.photo(data)
    if list(picture.size) != q["shape"]:
        raise ValueError("Changed extent")
    return picture


def solution(book, page, answer, status, stream, seen):
    if (page is None) != (answer is None):
        raise ValueError("Page/answer mismatch")
    return dict(
        status=status,
        page=ledger.summary(page) if page else None,
        answer=ledger.archive(stream, seen, answer) if answer else None,
    )


def write(book, proc, trunk, delta, eye, index, rows, provided, photos, stream, seen):
    start = device.tick()
    images = [load(r, photos) for r in rows]
    planes = [prompt.Plane.prepare(proc, im, prompt.ASK) for im in images]
    prepare = device.tick()
    locations = [observe(eye, index, im) for im in images]
    focus_end = device.tick()
    generated = library.titles(trunk, proc, planes, delta)
    title_end = device.tick()
    calls = []
    records = []
    cache = {}
    for j, (q, g, points) in enumerate(zip(rows, generated, locations, strict=True)):
        output = {}
        records.append(
            dict(
                png=q["png"],
                generated=dict(
                    limit=columns.MAX_TITLE, **responses.archive(stream, seen, g)
                ),
                focus={
                    k: focus.store_focus(stream, seen, p) for k, p in points.items()
                },
                arms=output,
            )
        )
        titles = {"generated": g, **{k: p.title or g for k, p in points.items()}}
        # A separate diagnostic has the printed page supplied. It cannot modify a title.
        titles["provided"] = Given(provided[2 * q["pair"] + q["side"]])
        for arm, title in titles.items():
            key = j, title.complete, title.text
            if key not in cache:
                table, status = library.read_page(book, title)
                cache[key] = [table, status, None]
                if table is not None:
                    calls.append((key, j, table))
            output[arm] = dict(title=title.text, complete=title.complete)
    opened = device.tick()
    for start_idx in range(0, len(calls), 4):
        jobs = calls[start_idx : start_idx + 4]
        answers = prev.page_jobs(
            trunk,
            proc,
            delta,
            [planes[j] for _, j, _ in jobs],
            [p for _, _, p in jobs],
            False,
        )
        for (key, _, _), answer in zip(jobs, answers, strict=True):
            cache[key][2] = answer
    wrote = device.tick()
    for j, r in enumerate(records):
        for arm, row in r["arms"].items():
            page, status, answer = cache[j, row["complete"], row["title"]]
            row.update(solution(book, page, answer, status, stream, seen))
    return records, dict(
        calls=len(calls),
        prep=prepare - start,
        locate=focus_end - prepare,
        headings=title_end - focus_end,
        shelf=opened - title_end,
        write=wrote - opened,
        archive=device.tick() - wrote,
    )


def run(src, locator, base):
    clock = c.start()
    if RECEIPT.exists() or DEST.exists():
        raise FileExistsError(RECEIPT)
    files, model, prior, source = bind(src, locator, base)
    book = d.forms.Atlas()
    index = {k: book.alphabet(illustrated=(k == "expanded")) for k in ARMS[1:3]}
    provided = [name for name, _ in d.matches(book)]
    assert len(provided) == source["subjects"]
    cases = source["cases"]
    seen = set()
    outputs = []
    cost = []
    gpu = {}
    with TemporaryDirectory(dir=d.W) as temp:
        where = Path(temp) / "closed"
        where.mkdir()
        with ZipFile(where / FILES[1], "x") as stream, ZipFile(
            d.W / "questions.zip"
        ) as photos:
            proc = prev.prepare.views.processor()
            surface.partner()
            with device.open_reader(gpu) as trunk:
                delta = prev.activate(trunk, prior, "adapted")
                eye = subject.Locator.restore(
                    model["weights"],
                    focus.c.read(focus.alphabet.ALPHABET, model["alphabet"])["shapes"],
                    trunk.device,
                )
                t = device.tick()
                for j in range(0, len(cases), 4):
                    rows, stamp = write(
                        book,
                        proc,
                        trunk,
                        delta,
                        eye,
                        index,
                        cases[j : j + 4],
                        provided,
                        photos,
                        stream,
                        seen,
                    )
                    outputs.extend(rows)
                    cost.append(stamp)
                    if j % 32 == 0 or len(outputs) == len(cases):
                        print(
                            "queries",
                            len(outputs),
                            len(seen),
                            round(device.tick() - t, 2),
                            flush=True,
                        )
        assert gpu["base"] == prior["gpu"]["base"] and len(outputs) == len(cases)
        c.rows(where / FILES[0], outputs)
        c.rows(where / FILES[2], cost)
        archives = {name: c.sha(where / name) for name in FILES}
        c.verify(files)
        where.rename(DEST)
    report = dict(
        bindings=files,
        files=archives,
        src=src,
        locator=locator,
        base=base,
        questions=len(cases),
        total={k: sum(r[k] for r in cost) for k in cost[0]},
        gpu=gpu,
        members=len(seen),
        cost=c.cost(clock),
    )
    print("answers", c.save(RECEIPT, report), report["total"], report["cost"])


def verify(pin):
    r = c.read(RECEIPT, pin)
    c.verify(r["bindings"])
    if set(r["files"]) != set(FILES):
        raise ValueError("Incomplete response archive")
    for name in FILES:
        c.check(DEST / name, r["files"][name])
    return r


if __name__ == "__main__":
    run(*sys.argv[1:])
