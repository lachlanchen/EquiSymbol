"""Exercise the same production reader on all pages without seeing a scoring key."""

from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED
import gc
import sys
import torch
from PIL import Image, ImageDraw, ImageFont
from radial.stream_folio import png
from equisymbol import paper_search as app
from . import study as s, delivery
from .study import c

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_HASH = "ae7b7855e115a5966d8b1b3f80f254ccc117ec86f9965e202ee2940453837280"
SOURCES = [
    Path(x)
    for x in [
        "../ImagizedLanguageModel/artifacts/puro_2b_sources/puro-2b-v2.pdf",
        "../ImagizedLanguageModel/artifacts/platonic_representation_sources/paper.pdf",
        ".local/stream-v1/printed-lines/2301.08243.pdf",
    ]
]
MATERIAL = "whole.zip"
LEDGER = "whole.jsonl.gz"


def original():
    questions = c.read(s.path("questions"), delivery.QUESTION)
    for doc, path in zip(questions["documents"], SOURCES, strict=True):
        assert len(doc["prompts"]) == 8
        yield doc, c.check(path, doc["digest"])


def picture(q):
    font = ImageFont.truetype(str(FONT), 24)
    a, b, r, d = font.getbbox(q)
    im = Image.new("L", (r - a + 48, d - b + 48), 255)
    ImageDraw.Draw(im).text((24 - a, 24 - b), q, font=font, fill=0)
    return png(im)


class Repository:
    def __init__(self, archive):
        self.archive = archive
        self.seen = set()
        self.size = 0

    def keep(self, blob):
        key = c.digest(blob)
        if key not in self.seen:
            self.size += len(blob)
            assert self.size < 1400 << 20
            self.archive.writestr(key, blob)
            self.seen.add(key)
        return key

    def add(self, env):
        delivery.fixed(env)
        for name, blob in env.files.items():
            assert self.keep(blob) == env.record["hashes"][name]
        return env.record


def exercise(eng, doc, path, storage, *, writer=None):
    pages = doc["pages"]
    tick = perf_counter()
    idx = eng.open(path)
    setup = perf_counter() - tick
    meta = idx.paper.meta
    assert meta["pages"] == pages and [p["page"] for p in meta["sheets"]] == list(
        range(1, pages + 1)
    )
    rows = []
    types = ("typed", "photo") if writer is None else ("typed",)
    timings = {name: [] for name in types}
    for i, text in enumerate(doc["prompts"]):
        for kind in types:
            question = text if kind == "typed" else picture(text)
            addr = c.digest(text) if kind == "typed" else storage.keep(question)
            start = perf_counter()
            try:
                env = idx.ask(question, writer=writer)
            except ValueError as e:
                elapsed = perf_counter() - start
                record = None
                error = str(e)
            else:
                elapsed = perf_counter() - start
                record = storage.add(env)
                error = None
            timings[kind].append(elapsed)
            rows.append(
                dict(
                    source=doc["digest"],
                    index=i,
                    kind=kind,
                    question=addr,
                    seconds=elapsed,
                    record=record,
                    error=error,
                )
            )
    desc = dict(
        sha=doc["digest"],
        pages=pages,
        seconds=perf_counter() - tick,
        index_seconds=setup,
        query_seconds={
            k: dict(total=sum(v), median=median(v), maximum=max(v), times=v)
            for k, v in timings.items()
        },
        pixels=sum(p["width"] * p["height"] for p in meta["sheets"]),
        regions=meta["fields"],
        lines=meta["lines"],
        marks=meta["marks"],
        lost=meta["lost"],
        queries=len(rows),
        errors=sum(v["error"] is not None for v in rows),
    )
    print(
        doc["source"],
        pages,
        desc["regions"],
        desc["errors"],
        desc["seconds"],
        flush=True,
    )
    return desc, rows


def run(eng, group, archive, ledger, *, writer=None):
    info = []
    entries = []
    with ZipFile(s.W / archive, "x", compression=ZIP_STORED) as z:
        store = Repository(z)
        for doc, file in group:
            desc, rows = exercise(eng, doc, file, store, writer=writer)
            info.append(desc)
            entries.extend(rows)
            gc.collect()
    assert sum(x["pages"] for x in info) == 117 and len(entries) == (
        24 if writer else 48
    )
    return dict(
        files={archive: c.sha(s.W / archive), ledger: c.rows(s.W / ledger, entries)},
        documents=info,
        blobs=len(store.seen),
        bytes=store.size,
    )


def main(pin):
    t, b = s.begin(
        "whole",
        *delivery.release(),
        s.R / "whole.py",
        c.check(s.path("delivery"), pin),
        c.check(FONT, FONT_HASH),
    )
    s.read("delivery", pin)
    torch.set_num_threads(1)
    items = list(original())
    b.update(c.pins(SOURCES))
    start = perf_counter()
    engine = app.Engine.load()
    setup = perf_counter() - start
    out = run(engine, items, MATERIAL, LEDGER)
    s.finish("whole", t, b, load_seconds=setup, **out)


if __name__ == "__main__":
    main(sys.argv[1])
