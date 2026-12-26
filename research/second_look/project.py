"""Generate every reading from a single page, including all pilot erasures."""

from collections import Counter
from functools import lru_cache
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from equisymbol.visual_dialogue import change_field as field, page_phase, ink
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.twin_print import draw, pairs, project as twins
from research.printed_language import project as pilot, study as native
from research.spacing_transfer import study as old
from . import study as s, prints

FOLDER = s.W / "inputs"
TURNS = "turns.jsonl.gz"
MASKS = "windows.jsonl.gz"
N = 2496


def images(record):
    fit = s.base.read("pairs", record["course"])
    choice = c.consume(pairs.RESERVED, fit["files"][pairs.RESERVED.name])
    with twins.Pages(s.base.read("data", record["experiment"]), False) as cache:
        for i, p in enumerate(choice):
            assert p["ordinal"] == i
            for j, q in enumerate(p["examples"]):
                assert "answer" not in q and "labels" not in q
                for number, face in enumerate(draw.LAYOUTS):
                    item = cache.turns[4 * i + 2 * j + number]
                    page = draw.page(p["passage"], q["question"], face)
                    assert (i, j, face, p["id"], ink.visual_hash(page)) == (
                        item["ordinal"],
                        item["i"],
                        item["layout"],
                        item["id"],
                        item["source"],
                    )
                    req = dict(
                        id=p["id"],
                        layout=face,
                        article=i,
                        question=j,
                        panel="reserved",
                        condition="normal",
                    )
                    yield dict(req, place="end"), page
                    src, question = prints.fields(p["passage"], q["question"], face)
                    yield dict(req, place="first"), prints.insert(src, question)
    for item in pilot.source_records():
        case = item["original_case"]
        if case.startswith("qa_"):
            _, number, q, *_ = case.split("_")
            yield (
                dict(
                    id=item["id"],
                    panel="pilot",
                    article=int(number) - 1,
                    question="ab".index(q),
                    layout=item["layout"],
                    place="end",
                    condition=item["condition"],
                ),
                pilot.image(item),
            )


def variants(meta, focus, height):
    last = max(0, height - field.HEIGHT)
    if meta["panel"] == "reserved":
        yield "full", None
        yield "last", last
    yield "predicted", focus.top


def construct(data, net, bank):
    points = []
    turns = []
    use = Counter()
    for k, (req, img) in enumerate(images(data)):
        t = perf_counter()
        focus = net.read(img)
        points.append(
            dict(
                k=k,
                rgb=focus.rgb,
                h=img.height,
                top=focus.top,
                mass=focus.mass,
                profile=list(focus.rows[::8]),
                seconds=perf_counter() - t,
            )
        )
        whole, back = page_phase.project(img, "flow")
        if back.recover(whole).tobytes() != img.tobytes():
            raise ArithmeticError("Changed marks")
        plane = bank.plane(whole, 2560)
        for view, pos in variants(req, focus, img.height):
            planes = [plane]
            if pos is not None:
                crop = focus.crop(img, final=view == "last")
                planes.append(bank.plane(crop, 384))
            raw = bank.turn([None] * len(planes) + [s.base.QA], planes)
            key = req["panel"] + "/" + view
            use[key + "/cases"] += 1
            use[key + "/full"] += plane["n"]
            use[key + "/extra"] += sum(p["n"] for p in planes[1:])
            turns.append(
                dict(
                    req,
                    row=len(turns),
                    k=k,
                    task="qa",
                    source=ink.visual_hash(img),
                    pos=pos,
                    view=view,
                    variants={"intact": raw},
                )
            )
        if (k + 1) % 192 == 0:
            print("input", k + 1, len(turns), flush=True)
    assert len(points) == 960 and len(turns) == N
    return turns, points, use


def main(pin, prior, books):
    t = s.begin("data")
    state = s.read("fit", pin)
    check = old.read("recount", prior)
    audit = native.read("recount", books)
    assert check["passed"] and audit["passed"] and native.QA == s.base.QA
    flow = old.read("result", check["result"])
    seal = old.read("sealed", flow["sealed"])
    write = old.read("write", seal["write"])
    work = old.read("data", write["data"])
    original = s.base.read("data", work["experiment"])
    assert original["pairs"] == state["course"]
    net = field.Model.load(s.WEIGHTS, state["weights"])
    bound = state["bindings"] | s.bind(
        s.R / "project.py",
        s.path("fit"),
        s.WEIGHTS,
        old.path("recount"),
        native.path("recount"),
        s.base.path("data"),
        c.M / "page_phase.py",
        c.M / "ink.py",
        "research/printed_language/project.py",
        "research/twin_print/project.py",
    )
    refs = dict(
        fit=pin,
        course=state["course"],
        flow=prior,
        pilot=books,
        experiment=work["experiment"],
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        dest = Path(tmp) / "data"
        dest.mkdir()
        if FOLDER.exists():
            raise FileExistsError(FOLDER)
        with (dest / "surfaces").open("xb") as out:
            turns, points, use = construct(refs, net, prepare.Store(processor(), out))
        files = {
            TURNS: c.rows(dest / TURNS, turns),
            MASKS: c.rows(dest / MASKS, points),
            "surfaces": c.sha(dest / "surfaces"),
        }
        plan = responses.order(pilot.schedule(turns))
        dest.rename(FOLDER)
    s.publish(
        "data",
        t,
        bound,
        **refs,
        cases=len(turns),
        pages=len(points),
        positions=use,
        prediction_s=sum(x["seconds"] for x in points),
        schedule=plan,
        files=files,
    )


class Cache(prepare.Planes):
    def __init__(self, data):
        self.turns = list(c.consume(FOLDER / TURNS, data["files"][TURNS]))
        self.seq = pilot.schedule(self.turns)
        assert len(self.turns) == N and responses.order(self.seq) == data["schedule"]
        self.path = c.check(FOLDER / "surfaces", data["files"]["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=3)(self._uncached)


if __name__ == "__main__":
    main(*sys.argv[1:])
