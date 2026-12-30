"""A source-only view of the previous visual index, with no answers."""

from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from equisymbol import article as index
from equisymbol.optics import press
from radial.stream_folio import Glyph, Folio
from research.scientific_reading import study as sc, seal as before
from . import study as s
from .study import c

BOOK = "read-camera/archive.zip"
LOOK = "read-camera/index.jsonl.gz"
ORDER = ("match", "bm25")
FILES = (
    sc.R / "study.py",
    sc.R / "seal.py",
    sc.NATIVE,
    sc.FEATURES,
    "equisymbol/optics.py",
    "research/turn_memory/seal.py",
    sc.path("check"),
    sc.path("order"),
    sc.path("seal"),
    sc.path("read-camera"),
    s.R / "sources.py",
    s.S / "excerpts.py",
    "tests/test_article_answers.py",
)


def archive():
    test = sc.read("check", s.CHECK)
    assert test["verified"] and test["decision"]["locator"] == "match"
    ranked = sc.read("order", s.ORDER)
    assert (
        ranked["verified"] and ranked["check"] == s.CHECK and ranked["serving"] == "cpu"
    )
    assert ranked["results"]["camera"]["details"]["match"]["entire"] == s.QUESTIONS
    prior = sc.read("seal", test["seal"])
    assert prior["verified"] and prior["runs"]["camera"] == s.ARCHIVE
    archive = sc.read("read-camera", s.ARCHIVE)
    return archive, sc.file(archive, BOOK)


class Gallery:
    def __init__(self, archive):
        self.z = archive
        self.bank = index.visual.paint(" ").cells + press().cells
        self.material = lru_cache(maxsize=48)(self._material)

    def blob(self, k):
        b = self.z.read(k)
        assert c.digest(b) == k
        return b

    def __call__(self, info):
        if info["failure"] is not None:
            raise ValueError("Evidence image unavailable")
        item = self.material(info["png"], info["cuts"], info["n"])
        assert index.visual.stamp(item.visual) == info["ink"]
        return item

    def _material(self, png, cuts, n):
        data = self.blob(png)
        with Image.open(BytesIO(data)) as im:
            assert im.mode == "L" and im.format == "PNG"
            a = before.early.matrix(self.blob(cuts), n, im, self.bank)
            cells = tuple(
                self.bank[k] if k >= 0 else Glyph.from_image(im.crop((x, y, r, d)))
                for x, y, r, d, k, _ in a
            )
        return index.Reading(Folio(cells).strip_labels(), data, a)


def plan(ledger, z):
    gallery = Gallery(z)
    for i, paper in enumerate(ledger):
        other = ledger[(i + 1) % len(ledger)]
        assert paper["id"] != other["id"] and paper["queries"] and other["queries"]
        calls = []
        for j, item in enumerate(paper["queries"]):
            assert j == item["at"]
            control = other["queries"][j % len(other["queries"])]
            question = item["query"]
            gallery(question)
            relevant = {}
            for arm in s.ARMS:
                alt = arm == "other"
                doc = other if alt else paper
                task = control if alt else item
                ranking = "bm25" if arm == "bm25" else "match"
                positions = task["rank"][ranking]
                selected = positions[:1] if arm in ("picture", "single") else positions
                assert 1 <= len(selected) <= 5 and len(
                    {x["field"] for x in selected}
                ) == len(selected)
                frames = []
                for h in selected:
                    k = h["location"]
                    region = doc["regions"][k]
                    assert region["parent"] == h["field"]
                    gallery(region)
                    frames.append(dict(location=k, source=region))
                relevant[arm] = dict(
                    paper=doc["id"],
                    index=task["at"],
                    fields=frames,
                    symbols=arm not in ("picture", "gallery"),
                )
            # Give every method each ordinal equally often up to one remainder.
            calls.append(dict(key=item["key"], at=j, source=question, arms=relevant))
        yield dict(paper=paper["id"], ordinal=i, calls=calls)


def ordering(serial):
    k = serial % len(s.ARMS)
    return s.ARMS[k:] + s.ARMS[:k]


def interval(chunk):
    if chunk not in range(s.CHUNKS):
        raise ValueError(chunk)
    return range(100 * chunk, min(100 * (chunk + 1), s.SIZE))


def name(i):
    return f"calls/{i:03}.zip"


def source(pin):
    cfg = s.read("sources", pin)
    assert cfg["verified"] and cfg["camera"] == s.ARCHIVE
    records = list(s.rows(cfg, s.READY))
    assert len(records) == s.SIZE
    return records, archive()[1]


def main(check):
    t, b = s.begin("sources", *FILES)
    assert check == s.CHECK
    base, where = archive()
    roster = list(sc.rows(base, LOOK))
    with ZipFile(where) as z:
        clean = list(plan(roster, z))
    assert len(clean) == s.SIZE
    n = 0
    marks = {arm: [] for arm in s.ARMS}
    for article in clean:
        for row in article["calls"]:
            row["serial"] = n
            row["order"] = list(ordering(n))
            n += 1
            for arm, setting in row["arms"].items():
                marks[arm].append(sum(a["source"]["n"] for a in setting["fields"]))
    assert n == s.QUESTIONS
    files = {s.READY: c.rows(s.W / s.READY, clean)}
    counts = [sum(len(clean[i]["calls"]) for i in interval(k)) for k in range(s.CHUNKS)]
    s.finish(
        "sources",
        t,
        b,
        verified=True,
        archive=base["files"][BOOK],
        camera=s.ARCHIVE,
        check=check,
        papers=s.SIZE,
        questions=n,
        requests=n * len(s.ARMS),
        parts=counts,
        files=files,
        marks={
            k: dict(total=sum(v), maximum=max(v), median=float(np.median(v)))
            for k, v in marks.items()
        },
    )


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
