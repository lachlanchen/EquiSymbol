"""Place only complete page images in inference memory."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

from PIL import Image
from equisymbol.visual_dialogue import ink
from research.question_contrast.project import processor
from research.reading_field import fetch
from research.visual_dialogue import common as c, prepare, responses
from . import books, study as s


FOLDER = s.W / "planes"
TURNS = "turns.jsonl.gz"


def inputs(panel):
    assert len(panel["cases"]) == panel["books"]
    requests = [
        (x["ordinal"], f, x["prints"][f]) for x in panel["cases"] for f in s.FACES
    ]
    requests.append((-1, s.BLANK, panel["blank"]))
    assert len(requests) == len({h for _, _, h in requests}) == panel["images"]
    for i, (work, face, h) in enumerate(requests):
        src = c.check(books.PAGES / (h + ".png"), h)
        with Image.open(src) as img:
            assert img.mode == "RGB" and list(img.size) == panel["size"]
            if face == s.BLANK:
                assert img.getextrema() == ((255, 255),) * 3
            yield (
                dict(
                    row=i,
                    id=f"work-{work}-{face}",
                    work=work,
                    view=face,
                    source=h,
                    task="book",
                ),
                img.copy(),
            )


def construct(record, bank):
    for info, img in inputs(record):
        pic = bank.plane(img, 2560)
        assert pic["rgb"] == ink.visual_hash(img)
        request = bank.turn([None, s.earlier.BOOK], [pic])
        yield info | dict(variants={"intact": request})


def schedule(turns):
    return [
        (responses.Call(i, "intact", 640, len(row["variants"]["intact"]["ids"])),)
        for i, row in enumerate(turns)
    ]


def main(pin):
    t = s.begin("data")
    panel = s.read("panel", pin)
    b = panel["bindings"] | s.bind(
        *prepare.CODE,
        fetch.PATH,
        c.R / "responses.py",
        "research/question_contrast/project.py",
        "research/reading_field/fetch.py",
        s.R / "project.py",
        s.path("panel"),
    )
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    with TemporaryDirectory(dir=s.W) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir()
        with (out / "surfaces").open("xb") as f:
            bank = prepare.Store(processor(), f)
            turns = list(construct(panel, bank))
        seq = schedule(turns)
        assert len(bank.catalog) == panel["images"]
        files = {TURNS: c.rows(out / TURNS, turns), "surfaces": c.sha(out / "surfaces")}
        c.verify(b)
        out.rename(FOLDER)
    s.publish(
        "data",
        t,
        b,
        panel=pin,
        schedule=responses.order(seq),
        counts=Counter(x["view"] for x in turns),
        turns=len(turns),
        raw=bank.raw,
        positions=sum(x.n for (x,) in seq),
        files=files,
    )


class Cache(prepare.Planes):
    def __init__(self, record):
        self.turns = list(c.consume(FOLDER / TURNS, record["files"][TURNS]))
        self.path = c.check(FOLDER / "surfaces", record["files"]["surfaces"])
        self.seq = schedule(self.turns)
        assert responses.order(self.seq) == record["schedule"]
        assert len(self.turns) == record["turns"]
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=3)(self._uncached)


if __name__ == "__main__":
    main(*sys.argv[1:])
