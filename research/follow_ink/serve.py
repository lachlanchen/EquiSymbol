"""Each question alone through the camera, glyph layer and installed writer."""

from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import page_path, ink, mixed, reading
from research.visual_dialogue import responses
from . import closure, generate as g, machine, project, fit
from .study import E, R, W, M, LANGS, FITS, LIMIT, c, publish, start, receipt

OUTPUT = W / "serving"
VIEWS = ("photo", "exchanged", "typed")


def selection(pin, rule):
    c.check(E / "service.md", rule)
    audit = receipt("sight", pin)
    primary = receipt("result", audit["result"])
    if primary["freeze"] != audit["freeze"]:
        raise ValueError("Different closed arms")
    c.check(E / "grades.jsonl.gz", primary["rows"])
    seal = receipt("freeze", audit["freeze"])
    weights = g.matched(*seal["weights"])
    a = primary["decision"]["eligible"]
    selected = None if a is None else weights[FITS.index(a)]["weights"]
    return a, selected, audit, seal


def upgrade(public, a, pin):
    if a == "public":
        return public
    model = page_path.attach(public.model, fit.weights(a), label=a, expected=pin)
    return api.Reader(model, camera=public.camera)


def check_prompt(actual, want):
    if actual.ids != want.ids or len(actual.planes) != len(want.planes):
        raise ValueError("Different input positions")
    for a, b in zip(actual.planes, want.planes, strict=True):
        if a.grid != b.grid or not torch.equal(a.values, b.values):
            raise ValueError("Modified visual projection")


def records(bank, reader, arm, out):
    start_work = machine.now()
    energy = machine.sample(0)
    docs = project.material(bank.src, "panel")
    index = {r["key"]: r for r in docs}
    rows = []
    camera = []
    packets = set()

    def scan(sheet):
        pre = perf_counter()
        item = reader.ingest(reading.png(sheet.image))
        elapsed = perf_counter() - pre
        if ink.visual_hash(item.picture()) != ink.visual_hash(sheet.image):
            raise ValueError("Camera changed input")
        camera.append([elapsed, len(item.glyphs)])
        return item

    @lru_cache(maxsize=4)
    def page(key):
        return scan(project.picture_page(index[key], False))

    out.mkdir()
    with ZipFile(out / "marks.zip", "x") as archive, (out / "look.f32").open(
        "xb"
    ) as att:
        for r in bank.rows:
            if r["lang"] not in LANGS[:2]:
                continue
            doc = docs[r["row"] // 2]
            q = doc["questions"][r["row"] % 2]
            if q["id"] != r["id"]:
                raise ValueError("Questions reordered")
            im = scan(project.picture_question(doc, q, False))
            for view in VIEWS:
                target = bank.prompt(r["variants"][view])
                paper = page(doc["donor"] if view == "exchanged" else doc["key"])
                ask = im if view != "typed" else reader.ingest(q["ask"])
                checks = []

                def observer(actual):
                    check_prompt(actual, target)
                    checks.append(True)

                stamp = machine.now()
                with reader.model.stream(paper.visual(), reuse=False) as stream:
                    turn, plan = mixed.write(
                        stream, ask, limit=LIMIT, observe_prompt=observer
                    )
                    done = machine.now()
                    path = getattr(stream, "trail", None)
                    if checks != [True] or (path is None) != (arm == "public"):
                        raise ValueError("Missing original request or evidence")
                    rows.append(
                        dict(
                            **g.identity(r, view, len(rows)),
                            **responses.archive(archive, packets, turn.answer),
                            seconds=done - stamp,
                            route=plan["route"],
                            trace=g.record(att, path.weights if path else None),
                        )
                    )
            if len(rows) % 90 == 0:
                print(arm, len(rows), round(done - start_work, 2), flush=True)
    end = machine.now()
    energy_end = machine.sample(0)
    if len(rows) != 1260:
        raise ValueError("Need 210 full articles")
    c.rows(out / "answers.jsonl.gz", rows)
    seconds = [r["seconds"] for r in rows]
    return dict(
        files={p.name: c.sha(p) for p in sorted(out.iterdir())},
        responses=len(rows),
        scans=len(camera),
        camera_s=sum(x for x, y in camera),
        cuts=sum(y for x, y in camera),
        first_s=seconds[0],
        median_s=float(np.median(seconds)),
        p95_s=float(np.quantile(seconds, 0.95)),
        total_generation_s=sum(seconds),
        through_archive_s=end - start_work,
        decisions=sum(len(x["record"]["feedback"]) for x in rows),
        board=[energy, energy_end],
        joules=machine.consumed(energy, energy_end),
    )


def verify(bank, folder, meta, arm):
    for name, sha in meta["files"].items():
        c.check(folder / name, sha)
    actual = c.consume(folder / "answers.jsonl.gz", meta["files"]["answers.jsonl.gz"])
    expected = ((r, v) for r in bank.rows if r["lang"] in LANGS[:2] for v in VIEWS)
    unique = set()
    with ZipFile(folder / "marks.zip") as archive, (folder / "look.f32").open(
        "rb"
    ) as f:
        for i, ((r, v), x) in enumerate(zip_longest(expected, actual)):
            if any(x[k] != y for k, y in g.identity(r, v, i).items()):
                raise ValueError("Incomplete solo generation")
            a = responses.replay(archive, x, unique)
            if arm == "public":
                if x["trace"] is not None:
                    raise ValueError("Extra route")
            else:
                n = r["variants"][v]["planes"][0]["n"]
                if x["trace"]["offset"] != f.tell() or closure.attention(
                    f, x["trace"]
                ).shape != (len(a.feedback), n):
                    raise ValueError("Different page grid")
        if f.read(1) or sorted(archive.namelist()) != sorted(
            k + ".eqg" for k in unique
        ):
            raise ValueError("Trailing reply files")


def produce(sight, rule):
    tick = start("individual", budget=20)
    a, pin, audit, seal = selection(sight, rule)
    data = dict(
        bindings=c.pins(
            (
                E / "service.md",
                R / "serve.py",
                M / "print_page.py",
                M / "page_path.py",
                M / "session.py",
                M / "public.py",
                M / "mixed.py",
                M / "reading.py",
                "equisymbol/reading.py",
            )
        ),
        protocol=rule,
        sight=sight,
        freeze=audit["freeze"],
        selected=a,
        weight=pin,
        runs={},
    )
    if a is not None:
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        cv2.setNumThreads(1)
        with TemporaryDirectory(dir=W) as tmp, project.Bank(
            seal["projection"], "panel"
        ) as bank:
            folder = Path(tmp) / "output"
            folder.mkdir()
            time = perf_counter()
            with api.open_reader(device="0", model="public") as public:
                hot = machine.now()
                data["base_restore_s"] = hot - time
                data["about"] = public.model.about
                for name in ("public", a):
                    x = machine.now()
                    reader = upgrade(public, name, pin)
                    y = machine.now()
                    res = data["runs"][name] = records(
                        bank, reader, name, folder / name
                    )
                    res.update(install_s=y - x, about=reader.model.about)
                data.update(
                    peak=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),
                )
                if data["peak"] > 19 << 30:
                    raise MemoryError("GPU budget")
            for name, meta in data["runs"].items():
                verify(bank, folder / name, meta, name)
            folder.rename(OUTPUT)
    publish("individual", data, tick)


if __name__ == "__main__":
    produce(*sys.argv[1:])
