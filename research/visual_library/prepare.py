"""Render authenticated pages and questions from the new training families only."""

from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from radial.ilm.tokens import lexicon
from radial.stream_actions import Alphabet
from equisymbol.visual_dialogue import columns, prompt, volume as v
from research.visual_dialogue import common as c, prepare as views
from . import choose as d

CACHE = Path.home() / ".cache/equisymbol/visual-library"
LOCATION = CACHE / "inputs"
LABEL = d.E / "planes.json"
FILES = (
    *views.CODE,
    c.M / "columns.py",
    d.R / "prepare.py",
    "equisymbol/visible_reply.py",
)


def pins(pin):
    data = c.read(d.E / "requests.json", pin)
    assert data["bindings"] == d.checks()
    return {
        **data["bindings"],
        **views.bind("fit", d.GENERAL),
        **c.pins(FILES),
        str(d.E / "requests.json"): pin,
    }


def targets(table, q, codes):
    indices = tuple(q["address"])
    if not 0 < len(indices) < columns.MAX_ROWS or any(
        not 1 <= x <= len(table.rows) for x in indices
    ):
        raise ValueError("Illegal target row")
    glyphs = tuple(table.rows[i - 1].ink for i in indices)
    if [g.digest for g in glyphs] != q["marks"]:
        raise ValueError("The physical answer has changed")
    carrier, recovered = table.transmit(glyphs)
    if indices != recovered or carrier.ink.cells != glyphs:
        raise ValueError("The channel changed a training target")
    return tuple(codes[i] for i in (*recovered, table.receive(None)))


def rows(book, source, bank, alphabet, codes):
    for i, r in enumerate(source):
        page = book.lookup(r["title"])
        table, _ = v.table(book, page)
        assert (
            page.group == r["family"]
            and [x.ink.digest for x in table.rows] == r["rows"]
        )
        pp = bank.plane(table.render()[0], prompt.PAGE)
        assert pp["rgb"] == r["images"]["clear"]
        y = views.target(alphabet, r["title"])
        if len(y) > columns.MAX_TITLE:
            raise ValueError("Title would not fit at inference")
        for j, q in enumerate(r["questions"]):
            pq = bank.plane(d.student_photo(q), prompt.ASK)
            if pq["rgb"] != q["question"]:
                raise ValueError("Unrecognized visual question")
            identity = dict(index=i, j=j, pool=r["pool"], rank=r["rank"])
            yield dict(
                **identity, count=0, y=y, **bank.turn(columns.parts(False), [pq])
            )
            yield dict(
                **identity,
                count=len(table.rows),
                y=targets(table, q, codes),
                **bank.turn(columns.parts(True), [pp, pq]),
            )
        if i == 3 or (i + 1) % 256 == 0:
            print("pages", i + 1, bank.fp.tell(), flush=True)


def describe(data):
    output = {}
    for task, flag in (("title", False), ("page", True)):
        items = [r for r in data if bool(r["count"]) == flag]
        total = [len(r["ids"]) + len(r["y"]) - 1 for r in items]
        output[task] = dict(
            pools=Counter(r["pool"] for r in items),
            requests=len(items),
            tokens=sum(total),
            longest=max(total),
            targets=sum(len(r["y"]) for r in items),
            longest_answer=max(len(r["y"]) for r in items),
        )
    assert 0 < len(data) <= 16_384 and len(data) % 4 == 0
    return output


def build(pin):
    start = c.start()
    if LOCATION.exists() or LABEL.exists():
        raise FileExistsError(LOCATION)
    files = pins(pin)
    source = d.source(pin, "fit")
    proc = views.processor()
    views.address(proc)
    codes = columns.digits(proc.tokenizer)
    alphabet = Alphabet.qwen(lexicon().alphabet.spelling)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        out = Path(tmp) / "inputs"
        out.mkdir()
        with v.library() as book, (out / "surfaces").open("xb") as stream:
            store = views.Store(proc, stream)
            records = list(rows(book, source, store, alphabet, codes))
            summary = describe(records)
            sizes = dict(
                bytes=stream.tell(), raw=store.raw, distinct=len(store.catalog)
            )
        saved = {
            "surfaces": c.sha(out / "surfaces"),
            "turns.jsonl.gz": c.rows(out / "turns.jsonl.gz", records),
        }
        assert pins(pin) == files
        out.rename(LOCATION)
    result = dict(
        bindings=files,
        requests=pin,
        files=saved,
        counts=summary,
        storage=sizes,
        digits=codes,
        cost=c.cost(start),
    )
    print("cache", c.save(LABEL, result), summary, sizes, result["cost"], flush=True)


class Data(views.Planes):
    def __init__(self, pin):
        self.meta = c.read(LABEL, pin)
        if self.meta["bindings"] != pins(self.meta["requests"]):
            raise ValueError("Wrong edition of projected inputs")
        files = self.meta["files"]
        self.turns = list(
            c.consume(LOCATION / "turns.jsonl.gz", files["turns.jsonl.gz"])
        )
        assert self.meta["counts"] == describe(self.turns)
        self.digits = tuple(self.meta["digits"])
        self.path = c.check(LOCATION / "surfaces", files["surfaces"])
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)


if __name__ == "__main__":
    build(*sys.argv[1:])
