"""Use the 4,096 original training pages. All inputs are authenticated by pixel address."""

from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from equisymbol.visual_dialogue import (
    inline as m,
    illustration as form,
    prompt,
    volume as v,
)
from radial.stream_folio import Folio
from research.visual_dialogue import common as c, prepare as planes
from research.visual_library import prepare as pages, choose as old
from research.inline_glyphs import prepare as mx
from . import choose as d, spec

CACHE = Path.home() / ".cache/equisymbol/illustrated-guide"
TRAIN = CACHE / "training"
LABEL = d.E / "planes.json"
FILES = [*mx.FILES, d.R / "prepare.py", c.M / "illustration.py", mx.d.R / "prepare.py"]


def pins(pin):
    record = c.read(d.SOURCE, pin)
    assert record["bindings"] == d.pins() and record["qualified"]
    previous = c.read(pages.LABEL, mx.PAGE_PIN)
    assert previous["requests"] == d.history.LIB
    return {
        **record["bindings"],
        **previous["bindings"],
        str(d.SOURCE): pin,
        str(pages.LABEL): mx.PAGE_PIN,
        **c.pins(FILES),
    }


def target(table, pool, bank, ports, indices, lang):
    alphabet = bank.index.joint.alphabet
    codes = []
    photos = []
    typed = 0
    for k in indices:
        slot = table.rows[k]
        stroke = m.surface.Stroke(Folio((slot.ink,)), "picture", 1)
        address = ports.feedback(bank, stroke)
        if address != ports.pictures[k]:
            raise ValueError("Wrong row")
        codes.append(address)
        photos.append(slot.ink)
        spell = alphabet.encode(" " + spec.label(pool, slot.field, lang) + chr(10))
        for code in spell:
            mark = m.surface.Stroke(alphabet.action(code).strip_labels(), "word", 1)
            assert ports.feedback(bank, mark) == code and code not in ports.unused
        codes.extend(spell)
        typed += len(spell)
    packet, rows = table.transmit(photos)
    assert packet.ink.cells == tuple(photos) and rows == tuple(j + 1 for j in indices)
    assert ports.feedback(bank, m.surface.Stroke(Folio(()), "close", 1)) == prompt.END
    assert 0 < len(codes) < m.LIMIT
    return dict(y=[*codes, prompt.END], typed=typed, photos=len(rows))


def turns(book, source, pictures, store):
    ids = m.ports()
    ids.check(store.proc)
    index = m.surface.partner()
    for i, x in enumerate(source):
        page = book.lookup(x["title"])
        table, _ = v.table(book, page)
        assert (
            page.group == x["family"]
            and [r.ink.digest for r in table.rows] == x["rows"]
        )
        pp = pictures[x["images"]["clear"]]
        im, boxes = table.render()
        assert pp["rgb"] == d.ink.visual_hash(im)
        geometry = form.Layout.measure(im, boxes)
        geometry.weights(pp["grid"])
        bank = index.book(Folio(tuple(r.ink for r in table.rows)))
        pool = x["pool"]
        seq = spec.positions(pool, table)
        key = x["rank"]
        single, pair = spec.requested(key, seq)
        lang = spec.pick("teach/" + key, 2)
        choice = (
            ("broad", seq, lang),
            ("specific", [single], 1 - lang),
            ("intervention", [pair[0]], i % 2),
            ("intervention", [pair[1]], i % 2),
        )
        for j, (task, requested, lid) in enumerate(choice):
            language = ("en", "zh")[lid]
            q = d.question(pool, page.head, key, table, task, single, language, False)
            pq = store.plane(old.student_photo(q), prompt.ASK)
            turn = store.turn([None, None, form.INSTRUCTION], [pp, pq])
            assert not set(turn["ids"]) & set(ids.unused)
            yield dict(
                index=i,
                j=j,
                task=task,
                pool=pool,
                lang=language,
                layout=asdict(geometry),
                count=len(table.rows),
                supplied=task == "intervention",
                **target(table, pool, bank, ids, requested, language),
                **turn,
            )
        if not (i + 1) % 256:
            print("pages", i + 1, store.fp.tell(), flush=True)


def summary(data):
    if len(data) != 16384:
        raise ValueError("Missing training requests")
    for i in range(0, len(data), 4):
        a, b, x, y = data[i : i + 4]
        assert (
            a["lang"] != b["lang"]
            and x["planes"] == y["planes"]
            and x["ids"] == y["ids"]
        )
        assert x["y"][0] != y["y"][0] and x["y"][1:] != y["y"][1:]
    return dict(
        asks=len(data),
        pool=Counter(row["pool"] for row in data),
        tasks=Counter(row["task"] + "/" + row["lang"] for row in data),
        supplied=sum(int(row["supplied"]) for row in data),
        typed=sum(r["typed"] for r in data),
        photos=sum(r["photos"] for r in data),
        max_length=max(len(x["y"]) for x in data),
        max_query=max(len(x["ids"]) for x in data),
        supervised=sum(len(x["y"]) - int(x["supplied"]) for x in data),
    )


def build(pin):
    clock = c.start()
    if TRAIN.exists() or LABEL.exists():
        raise FileExistsError(TRAIN)
    files = pins(pin)
    source = old.source(d.history.LIB, "fit")
    proc = planes.processor()
    planes.address(proc)
    CACHE.mkdir(parents=True, exist_ok=True)
    with pages.Data(mx.PAGE_PIN) as base:
        originals = {
            p["rgb"]: p for r in base.turns if r["count"] for p in r["planes"][:1]
        }
    with TemporaryDirectory(dir=CACHE) as tmp:
        dest = Path(tmp) / "training"
        dest.mkdir()
        with v.library() as book, (dest / "surfaces").open("xb") as stream:
            store = planes.Store(proc, stream)
            data = list(turns(book, source, originals, store))
            counts = summary(data)
            storage = dict(
                bytes=stream.tell(),
                raw=store.raw,
                distinct=len(store.catalog),
                borrowed_pages=len(originals),
            )
        hashes = {
            "surfaces": c.sha(dest / "surfaces"),
            "turns.jsonl.gz": c.rows(dest / "turns.jsonl.gz", data),
        }
        assert pins(pin) == files
        dest.rename(TRAIN)
    body = dict(
        bindings=files,
        sources=pin,
        files=hashes,
        counts=counts,
        storage=storage,
        ports=vars(m.ports()),
        cost=c.cost(clock),
    )
    print("ready", c.save(LABEL, body), counts, storage, body["cost"])


class Data(mx.Data):
    def __init__(self, pin):
        self.meta = c.read(LABEL, pin)
        assert self.meta["bindings"] == pins(self.meta["sources"])
        assert self.meta["ports"] == {k: list(a) for k, a in vars(m.ports()).items()}
        files = self.meta["files"]
        self.turns = list(c.consume(TRAIN / "turns.jsonl.gz", files["turns.jsonl.gz"]))
        assert summary(self.turns) == self.meta["counts"]
        self.path = c.check(TRAIN / "surfaces", files["surfaces"])
        self.pages = pages.Data(mx.PAGE_PIN)
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)


if __name__ == "__main__":
    build(*sys.argv[1:])
