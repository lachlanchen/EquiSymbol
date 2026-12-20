"""Training projection. Reuse the original verified page tensors by address."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from equisymbol.visual_dialogue import inline as m, prompt, volume as v
from radial.stream_folio import Folio
from research.visual_dialogue import common as c, prepare as planes
from research.visual_library import prepare as pages, choose as old
from . import choose as d

CACHE = Path.home() / ".cache/equisymbol/inline-glyphs"
TRAIN = CACHE / "training"
LABEL = d.E / "planes.json"
PAGE_PIN = "5ebd1be7dc0082393ecffc62f4312d7ddb0915d4e9e305411e75aaea16e0861b"
FILES = [
    c.M / "inline.py",
    c.M / "library.py",
    d.R / "prepare.py",
    old.R / "prepare.py",
]


def pins(pin):
    cases = c.read(d.SOURCE, pin)
    assert cases["bindings"] == d.pins(cases["plan"])
    previous = c.read(pages.LABEL, PAGE_PIN)
    assert previous["requests"] == d.OLD
    return {
        **cases["bindings"],
        **previous["bindings"],
        str(d.SOURCE): pin,
        str(pages.LABEL): PAGE_PIN,
        **c.pins(FILES),
    }


def target(table, bank, ports, parts):
    alphabet = bank.index.joint.alphabet
    codes = []
    drawn = []
    typed = 0
    for part in parts:
        k = part["address"]
        slot = table.rows[k - 1]
        assert slot.field == part["field"] and slot.ink.digest == part["mark"]
        if part["picture"]:
            assert part["text"] is None
            stroke = m.surface.Stroke(Folio((slot.ink,)), "picture", 1)
            code = ports.feedback(bank, stroke)
            assert code == ports.pictures[k - 1]
            drawn.append(slot.ink)
            codes.append(code)
        else:
            assert part["text"] == slot.reading
            spell = alphabet.encode(slot.reading)
            assert 1 <= len(spell) <= d.BOUNDS[0]
            for code in spell:
                stroke = m.surface.Stroke(
                    alphabet.action(code).strip_labels(), "word", 1
                )
                assert ports.feedback(bank, stroke) == code and code not in ports.unused
            typed += len(spell)
            codes.extend(spell)
    packet, rows = table.transmit(drawn)
    assert packet.ink.cells == tuple(drawn)
    assert rows == tuple(x["address"] for x in parts if x["picture"])
    assert ports.feedback(bank, m.surface.Stroke(Folio(()), "close", 1)) == prompt.END
    assert 0 < len(codes) < m.LIMIT
    return dict(y=[*codes, prompt.END], typed=typed, photos=len(rows))


def turns(source, book, pictures, store):
    ids = m.ports()
    ids.check(store.proc)
    index = m.surface.partner()
    for i, row in enumerate(source):
        page = book.lookup(row["title"])
        t, _ = v.table(book, page)
        assert row["ordinal"] == i and page.group == row["family"]
        assert [s.ink.digest for s in t.rows] == row["rows"]
        pp = pictures[row["image"]]
        bank = index.book(Folio(tuple(r.ink for r in t.rows)))
        for j, q in enumerate(row["questions"]):
            pq = store.plane(old.student_photo(q), prompt.ASK)
            assert pq["rgb"] == q["question"]
            item = store.turn([None, None, m.INSTRUCTION], [pp, pq])
            assert not set(item["ids"]) & set(ids.unused)
            yield dict(
                index=i,
                j=j,
                pool=row["pool"],
                count=len(t.rows),
                rank=row["rank"],
                **item,
                **target(t, bank, ids, q["pieces"]),
            )
        if (i + 1) % 512 == 0:
            print(i + 1, store.fp.tell(), flush=True)


def summary(data):
    seq = [len(r["ids"]) + len(r["y"]) - 1 for r in data]
    cases = len(data)
    assert 4096 <= cases <= 12288 and cases % 64 == 0
    return dict(
        total_tokens=sum(seq),
        max_sequence=max(seq),
        max_answer=max(len(r["y"]) for r in data),
        counts=Counter(r["pool"] for r in data),
        pages=cases // 4,
        requests=cases,
        typed=sum(r["typed"] for r in data),
        photo=sum(r["photos"] for r in data),
        end=cases,
    )


def build(pin):
    clock = c.start()
    if TRAIN.exists() or LABEL.exists():
        raise FileExistsError(TRAIN)
    files = pins(pin)
    source = d.source(pin, "fit")
    proc = planes.processor()
    planes.address(proc)
    CACHE.mkdir(parents=True, exist_ok=True)
    with pages.Data(PAGE_PIN) as base:
        originals = {
            p["rgb"]: p for r in base.turns if r["count"] for p in r["planes"][:1]
        }
    with TemporaryDirectory(dir=CACHE) as tmp:
        dest = Path(tmp) / "training"
        dest.mkdir()
        with v.library() as book, (dest / "surfaces").open("xb") as stream:
            store = planes.Store(proc, stream)
            data = list(turns(source, book, originals, store))
            counts = summary(data)
            storage = dict(
                bytes=stream.tell(),
                raw=store.raw,
                distinct=len(store.catalog),
                borrowed_pages=len({r["planes"][0]["rgb"] for r in data}),
            )
        hashes = {
            "surfaces": c.sha(dest / "surfaces"),
            "turns.jsonl.gz": c.rows(dest / "turns.jsonl.gz", data),
        }
        assert files == pins(pin)
        dest.rename(TRAIN)
    result = dict(
        requests=pin,
        files=hashes,
        bindings=files,
        counts=counts,
        storage=storage,
        ports=vars(m.ports()),
        cost=c.cost(clock),
    )
    print(c.save(LABEL, result), counts, storage, result["cost"])


class Data(planes.Planes):
    def __init__(self, pin):
        self.meta = c.read(LABEL, pin)
        assert self.meta["bindings"] == pins(self.meta["requests"])
        assert self.meta["ports"] == {k: list(vs) for k, vs in vars(m.ports()).items()}
        files = self.meta["files"]
        self.turns = list(c.consume(TRAIN / "turns.jsonl.gz", files["turns.jsonl.gz"]))
        assert summary(self.turns) == self.meta["counts"]
        self.path = c.check(TRAIN / "surfaces", files["surfaces"])
        self.pages = pages.Data(PAGE_PIN)
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=12)(self._uncached)

    def prompt(self, record):
        first, second = record["planes"]
        page = prompt.Plane(
            self.pages._load(first["offset"], first["size"]), tuple(first["grid"])
        )
        photo = prompt.Plane(
            self._load(second["offset"], second["size"]), tuple(second["grid"])
        )
        for plane, ref in [(page, first), (photo, second)]:
            if plane.length != ref["n"] or plane.values.shape != (
                4 * plane.length,
                1536,
            ):
                raise ValueError("Plane changed")
        return prompt.Prompt(tuple(record["ids"]), (page, photo))

    def close(self):
        super().close()
        self.pages.close()


if __name__ == "__main__":
    build(*sys.argv[1:])
