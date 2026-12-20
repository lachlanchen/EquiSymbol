"""Reserve a disjoint set of book leaves without generating any questions."""

from hashlib import sha256
from pathlib import Path
import sys
import fitz
from research.scan_alphabet import choose as prior_pages
from research.scan_alphabet.choose import c, plates, BOOKS

E = c.BASE / "paired-ink"
R = Path("research/paired_ink")
W = c.HOME / "paired-ink"
STUDY = E / "protocol.md"
OUT = E / "sources.json"
PREVIOUS = "d1b212faec54f6fcb1c191627e1d11c0b20b61d99600347c9d6ed208db8e3aa0"


def pictures(receipt):
    for row in receipt["cases"]:
        yield row, plates.acquire(row)


def rank(book, i):
    return sha256(f"paired-ink/1200376/{book}/{i}".encode("ascii")).hexdigest()


def reserve(plan):
    start = c.start()
    if OUT.exists():
        raise FileExistsError(OUT)
    c.check(STUDY, plan)
    history = prior_pages.previous() + c.read(prior_pages.OUT, PREVIOUS)["cases"]
    known = {r["id"] for r in history}
    rasters = {r["raster"] for r in history}
    # The general rendered-page study released development and test only.
    prior = set(plates.existing("dev")) | set(plates.existing("test"))
    binding = {
        str(STUDY): plan,
        str(prior_pages.OUT): PREVIOUS,
        str(prior_pages.old.SOURCE): prior_pages.PREVIOUS,
        **c.pins(
            [
                R / "choose.py",
                prior_pages.R / "choose.py",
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
