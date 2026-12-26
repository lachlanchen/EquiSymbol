"""Place only questions and complete page images in inference memory."""

from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import sys

from PIL import Image
from equisymbol.visual_dialogue import ink
from research.question_contrast.project import processor
from research.reading_field import fetch
from research.visual_dialogue import common as c, prepare, responses
from . import select, study as s


FOLDER = s.W / "planes"
TURNS = "turns.jsonl.gz"


def inputs(record):
    cases = list(c.consume(select.SRC, record["files"][select.SRC.name]))
    assert s.VIEWS == tuple(record["views"]) and record["ready"]
    assert len(cases) == record["turns"] == 12 * record["articles"]
    with ZipFile(c.check(select.SHEETS, record["files"][select.SHEETS.name])) as z:
        photos = set()
        for i, x in enumerate(cases):
            article = record["cases"][i // 12]["id"]
            q = (i // 6) % 2
            v = s.VIEWS[i % 6]
            assert (i, article, q, v) == (
                x["row"],
                x["article"],
                x["question"],
                x["view"],
            )
            assert x["id"] == f"{article}-{q}-{v}"
            if v in s.VISUAL:
                assert "typed" not in x
                name = x["source"] + ".png"
                raw = z.read(name)
                assert c.digest(raw) == x["source"]
                photos.add(name)
                with Image.open(BytesIO(raw)) as src:
                    assert list(src.size) == x["size"] and src.mode == "RGB"
                    yield x, src.copy()
            else:
                assert c.digest(x["typed"].encode()) == x["source"]
                yield x, None
        assert set(z.namelist()) == photos and record["distinct"] == len(photos) == len(
            z.namelist()
        )


def construct(record, bank):
    for i, (x, img) in enumerate(inputs(record)):
        if img is None:
            p = bank.turn([x["typed"]], [])
        else:
            pic = bank.plane(img, 2560)
            assert pic["rgb"] == ink.visual_hash(img)
            p = bank.turn([None, s.QA], [pic])
        yield dict(
            row=i,
            id=x["id"],
            task="news",
            article=x["article"],
            question=x["question"],
            view=x["view"],
            source=x["source"],
            variants={"intact": p},
        )


def schedule(turns):
    return [
        (responses.Call(i, "intact", 128, len(row["variants"]["intact"]["ids"])),)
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
        assert len(bank.catalog) == panel["distinct"]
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
