"""Blind transfer from typeset reading to full document scans. Source projection only."""

from collections import Counter
from functools import lru_cache
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from equisymbol.visual_dialogue import ink, layout, prompt, reading
from research.visual_dialogue import common as c, prepare, responses as r
from research.document_reading import enroll, larger
from . import fit

LIMIT = 2048
ROOT = prepare.CACHE.parent / "reading-ahead" / "documents"
CODE = (
    fit.R / "scans.py",
    c.M / "layout.py",
    c.M / "reading.py",
    "equisymbol/located.py",
    "equisymbol/scan_vision.py",
    "equisymbol/scan_pixels.py",
    "research/document_reading/enroll.py",
    "research/document_reading/larger.py",
    *prepare.CODE,
)
FILES = ("turns.jsonl.gz", "surfaces")


def prepare_page(raw, detector):
    sheet = reading.take(raw, detector)
    frame = sheet.picture()
    if ink.visual_hash(frame) != ink.visual_hash(ink.photo(raw)):
        raise ArithmeticError("A region edit changed the scan")
    return frame, len(sheet.glyphs)


def question(value, tokenizer):
    line = c.COPY["en"] + value
    stream = reading.take(line)
    if stream.lexical(tokenizer) != line:
        raise ValueError("Unrecoverable typed input")
    return line, stream.picture()


def materialize(detector, bank, panel, data, pages):
    reader = {}
    seconds = 0.0
    for j, row in enumerate(panel):
        assert row["timing"] == j
        assert row["document"] != pages[row["donor"]]["document"]
        scans = []
        for key in (row["page"], row["donor"]):
            if key not in reader:
                raw = data[key]
                assert c.digest(raw) == pages[key]["encoded"]
                t = perf_counter()
                frame, n = prepare_page(raw, detector)
                seconds += perf_counter() - t
                reader[key] = dict(
                    plane=bank.plane(frame, LIMIT),
                    regions=n,
                    encoded=pages[key]["encoded"],
                )
            scans.append(reader[key])
        line, question_image = question(row["question"], bank.proc.tokenizer)
        q = bank.plane(question_image, prompt.ASK)
        original, donor = (x["plane"] for x in scans)
        if original["rgb"] == donor["rgb"]:
            raise ValueError("Identical donor")
        variants = {}
        for v in c.VIEWS:
            pictures = [donor if v == "replacement" else original]
            if v != "typed":
                pictures.append(q)
            variants[v] = bank.turn(prompt.roles(line, True, v != "typed"), pictures)
        yield dict(
            row=j,
            id=row["id"],
            index=row["index"],
            task="reading",
            page_rgb=original["rgb"],
            replacement=donor["rgb"],
            question=line,
            question_rgb=q["rgb"],
            variants=variants,
            clean=row["clean"],
            regions=[x["regions"] for x in scans],
            encoded=[x["encoded"] for x in scans],
        )
        if j % 16 == 15:
            print("project", j + 1, len(reader), round(seconds, 3), flush=True)


def summary(rows):
    if len(rows) != 256 or len({x["id"] for x in rows}) != 256:
        raise ValueError("Changed cohort")
    seen = {}
    for t in rows:
        for key, count in zip(t["encoded"], t["regions"], strict=True):
            assert seen.setdefault(key, count) == count
    groups = r.plan(rows)
    assert sum(map(len, groups)) == 768
    return dict(
        batches=len(groups),
        order=r.order(groups),
        pages=len(seen),
        regions=sum(seen.values()),
        empty=sum(not n for n in seen.values()),
        clean=sum(row["clean"] for row in rows),
        views=dict(Counter(q.key for g in groups for q in g)),
        largest=max(q.n for g in groups for q in g),
    )


def check(rows, source, meta):
    panel = enroll.selected(source)
    pages = {u["page"]: u for u in source}
    for row, ref in zip(rows, panel, strict=True):
        assert row["encoded"] == [
            pages[ref[key]]["encoded"] for key in ("page", "donor")
        ]
        assert (
            row["id"] == ref["id"]
            and row["index"] == ref["index"]
            and row["clean"] == ref["clean"]
        )
        assert row["question"] == c.COPY["en"] + ref["question"]
    assert summary(rows) == meta["summary"]


class Scans(prepare.Planes):
    def __init__(self, pin):
        self.meta = fit.load("scans/sources", pin)
        files = self.meta["files"]
        self.turns = list(c.consume(ROOT / FILES[0], files[FILES[0]]))
        self.path = c.check(ROOT / FILES[1], files[FILES[1]])
        check(self.turns, enroll.verify(self.meta["originals"]), self.meta)
        self.fd = os.open(self.path, os.O_RDONLY)
        self._load = lru_cache(maxsize=8)(self._uncached)


def project(originals, requests, protocol, method, planes):
    os.umask(0o077)
    clock = c.start()
    path = fit.fresh("scans/sources")
    if ROOT.exists():
        raise FileExistsError(ROOT)
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    prior = c.closed("planes-panel.json", planes)
    bindings = {
        **prior["bindings"],
        **c.pins(CODE),
        str(c.E / "planes-panel.json"): planes,
        str(fit.E / "protocol.md"): protocol,
        str(fit.E / "scans.md"): method,
        str(layout.WEIGHT): layout.CHECKSUM,
        str(larger.REQUESTS): requests,
        str(enroll.PUBLIC): originals,
    }
    c.verify(bindings)
    info, _ = larger.signed(requests)
    assert info["binding"]["originals"] == originals
    src, data = enroll.originals(originals)
    panel = enroll.selected(src)
    assert len({u["document"] for u in panel}) == 256
    pages = {u["page"]: u for u in src}
    detector = layout.detector()
    processor = prepare.processor()
    prepare.address(processor)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp) / "reserve"
        folder.mkdir()
        with (folder / FILES[1]).open("xb") as handle:
            bank = prepare.Store(processor, handle)
            rows = list(materialize(detector, bank, panel, data, pages))
        c.rows(folder / FILES[0], rows)
        meta = dict(
            bindings=bindings,
            files={k: c.sha(folder / k) for k in FILES},
            summary=summary(rows),
            originals=originals,
            requests=requests,
            limit=LIMIT,
            bytes=sum((folder / k).stat().st_size for k in FILES),
            detector_parameters=16205,
            cost=c.cost(clock),
        )
        check(list(c.consume(folder / FILES[0], meta["files"][FILES[0]])), src, meta)
        c.verify(bindings)
        folder.rename(ROOT)
    print("pages", c.save(path, meta), meta["summary"], flush=True)


if __name__ == "__main__":
    project(*sys.argv[1:])
