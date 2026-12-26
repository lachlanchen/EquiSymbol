"""Convert both layouts to exactly restorable planes. Never open reserved spans."""

from pathlib import Path
from functools import lru_cache
from tempfile import TemporaryDirectory
import sys
import os

from research.question_contrast.project import processor
from research.printed_language import project as pilot
from research.reading_field import fetch
from research.visual_dialogue import common as c, prepare, responses
from . import draw, pairs, study as s

TRAIN = "lessons.jsonl.gz"
TEST = "requests.jsonl.gz"


def examples(r, bank, fit):
    faces = set()
    for i, item in enumerate(r["examples"]):
        assert fit == ("labels" in item) and fit == ("answer" in item)
        group = []
        for style in draw.LAYOUTS:
            image = draw.page(r["passage"], item["question"], style)
            plane = bank.plane(image, 2560)
            if plane["rgb"] in faces:
                raise ValueError("Two requests have the same ink")
            faces.add(plane["rgb"])
            assert plane["n"] == image.height
            turn = bank.turn([None, s.QA], [plane])
            group.append(dict(layout=style, source=plane["rgb"], turn=turn))
        if fit:
            yield dict(
                id=r["id"],
                i=i,
                examples=[
                    dict(item, target=r["examples"][i]["labels"]) for item in group
                ],
            )
        else:
            for f in group:
                yield dict(
                    id=r["id"],
                    i=i,
                    layout=f["layout"],
                    source=f["source"],
                    view="normal",
                    task="qa",
                    ordinal=r["ordinal"],
                    variants={"intact": f["turn"]},
                )


def main(pin):
    t = s.begin("data")
    meta = s.read("pairs", pin)
    assert meta["eligible"] and draw.DIGEST == meta["face"]
    bound = meta["bindings"] | s.bind(
        *prepare.CODE,
        fetch.PATH,
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
        c.R / "responses.py",
        s.R / "project.py",
        s.path("pairs"),
    )

    def rows(file):
        return c.consume(file, meta["files"][file.name])

    if s.INPUT.exists():
        raise FileExistsError(s.INPUT)
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "planes"
        out.mkdir()
        train = []
        exam = []
        with (out / "surfaces").open("xb") as stream:
            bank = prepare.Store(processor(), stream)
            for j, r in enumerate(rows(pairs.FITTING)):
                lessons = list(examples(r, bank, True))
                train.append(dict(id=r["id"], lessons=lessons))
                if (j + 1) % 128 == 0:
                    print("paired pages", j + 1, flush=True)
            for r in rows(pairs.RESERVED):
                for e in examples(r, bank, False):
                    exam.append(dict(row=len(exam), **e))
        assert len(train) == meta["fitting"] and len(exam) == 4 * meta["reserved"]
        n_images = 4 * len(train) + len(exam)
        assert len(bank.catalog) == n_images
        sequence = pilot.schedule(exam)
        questions = [
            q for r in train for lesson in r["lessons"] for q in lesson["examples"]
        ]
        info = dict(
            images=len(questions),
            labels=sum(len(q["target"]) for q in questions),
            patches=sum(q["turn"]["planes"][0]["n"] for q in questions),
            largest=max(
                len(q["turn"]["ids"]) + len(q["target"]) - 1 for q in questions
            ),
        )
        files = {
            TRAIN: c.rows(out / TRAIN, train),
            TEST: c.rows(out / TEST, exam),
            "surfaces": c.sha(out / "surfaces"),
        }
        c.verify(bound)
        out.rename(s.INPUT)
    s.publish(
        "data",
        t,
        bound,
        pairs=pin,
        files=files,
        images=n_images,
        test=len(exam),
        n=len(train),
        info=info,
        schedule=responses.order(sequence),
    )


class Pages(prepare.Planes):
    def __init__(self, data, fit):
        key = TRAIN if fit else TEST
        self.turns = list(c.consume(s.INPUT / key, data["files"][key]))
        self.path = c.check(s.INPUT / "surfaces", data["files"]["surfaces"])
        if fit:
            assert len(self.turns) == data["n"]
        else:
            assert len(self.turns) == data["test"]
            self.seq = pilot.schedule(self.turns)
            assert responses.order(self.seq) == data["schedule"]
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=6)(self._uncached)

    def prompts(self, items):
        return [self.prompt(r) for r in items]


if __name__ == "__main__":
    main(*sys.argv[1:])
