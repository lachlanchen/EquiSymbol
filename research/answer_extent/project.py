"""Freeze the first readings from untouched image sources, with no QA keys."""

from collections import Counter
import os
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import answer_extent as a, ink
from research.visual_dialogue import common as c, prepare, responses
from research.question_contrast.project import processor
from research.reading_field import fetch
from research.twin_print import pairs, draw
from research.printed_language import project as pilot, study as pilot_study
from research.spacing_transfer import study as old, seal as flow

from . import study as s

BANK = s.W / "pages"
TURNS = "initial.jsonl.gz"


def inputs(meta):
    for f, name in ((pairs.FITTING, "train"), (pairs.RESERVED, "reserved")):
        for i, r in enumerate(c.consume(f, meta["files"][f.name])):
            assert len(r["examples"]) == 2
            if name == "reserved":
                assert i == r["ordinal"]
            for j, q in enumerate(r["examples"]):
                for face in draw.LAYOUTS:
                    yield (
                        dict(
                            id=r["id"],
                            panel=name,
                            article=i,
                            question=j,
                            layout=face,
                            condition="normal",
                        ),
                        draw.page(r["passage"], q["question"], face),
                    )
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
                    condition=item["condition"],
                ),
                pilot.image(item),
            )


def key(r, other=False):
    return (
        r["panel"],
        r["article"],
        r["question"] ^ int(other),
        r["layout"],
        r["condition"],
    )


def first(plane, meta, source, row, bank):
    req = bank.turn([None, a.FIRST], [plane])
    return dict(
        meta,
        row=row,
        source=source,
        shown=plane["rgb"],
        task="qa",
        variants={"intact": req},
    )


def main(course, earlier, history):
    tick = s.begin("data")
    meta = s.base.read("pairs", course)
    assert meta["eligible"] and (meta["fitting"], meta["reserved"]) == (649, 96)
    assert a.FIRST == pilot_study.QA == s.base.QA
    _, answers = flow.restore(earlier)
    reserved = {
        r["row"]: r["source"]
        for r in answers
        if r["arm"] == "plane" and r["version"] == "flow"
    }
    assert len(reserved) == 384
    pilot_study.read("review", history)
    bound = meta["bindings"] | s.bind(
        *prepare.CODE,
        fetch.PATH,
        "research/reading_field/fetch.py",
        "research/question_contrast/project.py",
        c.R / "responses.py",
        s.R / "project.py",
        s.base.path("pairs"),
        old.path("sealed"),
        old.R / "seal.py",
        pilot_study.R / "project.py",
        pilot_study.path("review"),
        c.M / "page_phase.py",
    )
    if BANK.exists():
        raise FileExistsError(BANK)
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "pages"
        out.mkdir()
        turns = []
        count = Counter()
        patches = Counter()
        with (out / "surfaces").open("xb") as fp:
            bank = prepare.Store(processor(), fp)
            for row, (item, page) in enumerate(inputs(meta)):
                plane = bank.plane(a.sheet(page), a.PAGE)
                t = first(plane, item, ink.visual_hash(page), row, bank)
                if t["panel"] == "reserved":
                    assert plane["rgb"] == reserved[row - s.FITTING]
                turns.append(t)
                count[t["panel"]] += 1
                patches[t["panel"]] += plane["n"]
                if (row + 1) % 256 == 0:
                    print("page", row + 1, flush=True)
        assert count == dict(train=s.FITTING, reserved=384, pilot=192)
        assert len(turns) == len(set(map(key, turns))) == s.N
        assert set(map(key, turns)) == {key(t, True) for t in turns}
        files = {TURNS: c.rows(out / TURNS, turns), "surfaces": c.sha(out / "surfaces")}
        out.rename(BANK)
    s.publish(
        "data",
        tick,
        bound,
        course=course,
        earlier=earlier,
        history=history,
        files=files,
        count=count,
        patches=patches,
        schedule=responses.order(pilot.schedule(turns)),
    )


class Pages(prepare.Planes):
    def __init__(self, folder, key, file, rows=None):
        self.path = c.check(folder / file, key)
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=6)(self._uncached)
        if rows is not None:
            self.turns = rows
            self.seq = pilot.schedule(rows)


def source(data):
    turns = list(c.consume(BANK / TURNS, data["files"][TURNS]))
    assert (
        len(turns) == s.N and responses.order(pilot.schedule(turns)) == data["schedule"]
    )
    return Pages(BANK, data["files"]["surfaces"], "surfaces", turns)


if __name__ == "__main__":
    main(*sys.argv[1:])
