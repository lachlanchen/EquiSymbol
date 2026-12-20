"""Separate new pages from earlier localization and character-selection studies."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import sys
import fitz

from research import stream_plate_sources as plates
from research import stream_whole_sources as old
from research import stream_whole_questions as requests
from research.visual_dialogue import common as c

E = c.BASE / "scan-alphabet"
R = Path("research/scan_alphabet")
W = c.HOME / "scan-alphabet"
STUDY = E / "protocol.md"
OUT = E / "sources.json"
PREVIOUS = "d0832bf2728e03d468c6595e07b901a0985bf43d346883c196ec854e05386600"
BOOKS = plates.BOOKS[:2]
MIXED = (
    ("zh", "请把第一种字形旁边的中文题签打出来，再给我这张字形原图。"),
    ("en", "Show the last original drawing, then type its Chinese caption."),
)


def questions(i):
    bank = requests.requests(i)
    singles = [q for q in bank if q["kind"] == "single"]
    assert len(singles) == 16
    start = 2 * (i % 8)
    six = singles[start : start + 2] + [
        q for q in bank if q["kind"] in ("pair", "triple")
    ]
    for lang, text in MIXED:
        six.append(
            dict(
                language=lang,
                kind="mixed",
                question=text,
                prompt=c.digest(text.encode()),
            )
        )
    assert len(six) == 8 and len({q["prompt"] for q in six}) == 8
    return six


def inputs(i):
    return [
        {k: r[k] for k in ("language", "kind", "question", "prompt")}
        for r in questions(i)
    ]


def pictures(receipt):
    for row in receipt["cases"]:
        page = plates.acquire(row)
        assert row["questions"] == [q["prompt"] for q in inputs(row["ordinal"])]
        yield row, page


def previous():
    records = (
        old.earlier()
        + list(old.enrolled(old.BEFORE))
        + [r for part in ("fit", "dev", "test", "new") for r in old.inputs(part)]
        + old.selected(PREVIOUS)
    )
    return [r for r in records if r["book"] in BOOKS]


def rank(book, i):
    return sha256(f"scan-alphabet/1200364/{book}/{i}".encode("ascii")).hexdigest()


def reserve(plan):
    start = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    c.check(STUDY, plan)
    history = previous()
    known = {r["id"] for r in history}
    rasters = {r["raster"] for r in history}
    # The general rendered-page study released development and test only.
    prior = set(plates.existing("dev")) | set(plates.existing("test"))
    binding = {
        str(STUDY): plan,
        str(old.SOURCE): PREVIOUS,
        **c.pins(
            [
                R / "choose.py",
                "research/stream_whole_questions.py",
                "research/stream_whole_sources.py",
                "research/stream_plate_sources.py",
                c.BASE / "pages.json",
                c.BASE / "optical-panel.json",
            ]
        ),
    }
    cases = []
    books = {}
    for b in BOOKS:
        lo, hi, _ = plates.WINDOW[b]
        eligible = [
            i
            for i in range(lo, hi + 1)
            if plates.split(i) == "fit" and f"{b}/{i}" not in known
        ]
        ordered = sorted(eligible, key=lambda i: ((b, i) in prior, rank(b, i)))
        path = plates.source(b)
        n = skipped = 0
        with fitz.open(path) as doc:
            for i in ordered:
                image = plates.draw(doc, i)
                raster = plates.signature(image)
                if raster in rasters:
                    skipped += 1
                    continue
                ordinal = len(cases)
                original = plates.encode(image)
                png = c.digest(original)
                f = plates.PRIVATE / "inputs" / (png + ".png")
                if not f.exists():
                    c.install(f, lambda dest: dest.write(original))
                row = dict(
                    id=f"{b}/{i}",
                    book=b,
                    page=i,
                    ordinal=ordinal,
                    rank=rank(b, i),
                    general_optics=(b, i) in prior,
                    earlier=False,
                    raster=raster,
                    png=png,
                    size=list(image.size),
                    questions=[q["prompt"] for q in inputs(ordinal)],
                )
                assert plates.acquire(row).tobytes() == image.tobytes()
                cases.append(row)
                rasters.add(raster)
                n += 1
                if n == 32:
                    break
        if n != 32:
            raise ValueError("Not enough original pages")
        books[b] = dict(
            eligible_pages=len(ordered),
            earlier=sum(r["book"] == b for r in history),
            duplicate_skips=skipped,
            pages=n,
            prior_optical_pages=sum(
                x["general_optics"] for x in cases if x["book"] == b
            ),
            source=c.sha(path),
        )
    assert len({q["png"] for q in cases}) == 64
    info = dict(
        cases=cases,
        books=books,
        bindings=binding,
        history=sorted(known),
        fit_partition=True,
        cost=c.cost(start),
    )
    c.verify(binding)
    print("sources", c.save(OUT, info), books, info["cost"], flush=True)


if __name__ == "__main__":
    reserve(*sys.argv[1:])
