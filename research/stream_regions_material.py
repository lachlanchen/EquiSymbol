"""Additional illustrated works. Only opaque page numbers and luminance reach the model."""

from collections import Counter
from io import BytesIO
import copy
import os
import time
import numpy as np
from PIL import Image
from radial.stream_folio import png, size_ok
from research.stream_legend import ROOT, FONTROOT, sha, write, read
from research.emit_stream_inline import receipt, cpu
from research.stream_inline_material import digest, tight, reflow
from research.stream_print_material import FACE, Source, raster, urls, RECORD
from pathlib import Path
from research.stream_contrast_material import verify as verify_earlier, TARGET as EARLIER
from research.train_stream_regions import PUBLIC, LOCAL, PLAN

PRIOR = "19dfb33b3608ae191e6fe9b6b9ccb9f735aa2b95da846df2ff8966918f2405c8"

TEXT = ROOT / "more-print"
BOOKS = (15620, 19499, 25663, 36372, 43491, 52081, 63730)
VIEWS = ("serif", "sans", "binary")
MANIFEST = PUBLIC / "sources.json"
PAGES = LOCAL / "books"
HEADER = PAGES / "inputs.json"
TARGET = PAGES / "placement.json"
RULES = "01956d36e22eddab1eba18478b5c6fd1f0bf61d314b33673b38a79bf4b2523ce"


def pins():
    paths = [
        "research/stream_regions_material.py",
        "research/stream_contrast_material.py",
        "research/stream_print_material.py",
        "research/stream_inline_material.py",
        "radial/stream_folio.py",
    ]
    return {x: sha(x) for x in paths}


class LatinBook(type(Path())):
    def read_text(self):
        data = self.read_bytes()
        if b"iso-8859-1" not in data.lower():
            raise ValueError("Unexpected book charset")
        return data.decode("latin-1")


class Work(Source):
    def __init__(self, n):
        super().__init__(n)
        self.data = TEXT / str(n)
        self.html = self.data / (str(n) + "-h.htm")
        if n in (19499, 36372):
            self.html = LatinBook(self.html)


def verify(pin):
    verify_earlier(PRIOR)
    if not pin or sha(MANIFEST) != pin:
        raise ValueError("independent source digest needed")
    h = read(MANIFEST)
    if (
        h["sources"] != pins()
        or h["old"] != sha(RECORD)
        or h["earlier"] != PRIOR
        or h["views"] != list(VIEWS)
        or sha(HEADER) != h["inputs"]
        or h["plan"] != sha(PUBLIC / "plan.md")
        or h["material"] != sha(PUBLIC / "material.md")
        or h["placement"] != sha(TARGET)
    ):
        raise ValueError("altered source inventory")
    for n in BOOKS:
        address = h["works"][str(n)]
        book = Work(n)
        if sha(book.html) != address["html"] or any(
            sha(book.data / k) != v for k, v in address["files"].items()
        ):
            raise ValueError("damaged publication")
    return h


def inputs(pin):
    h = verify(pin)
    headers = read(HEADER)
    assert len(headers) == h["total"]
    for i, r in enumerate(headers):
        assert set(r) == {"source", "id"} and i == r["id"]
        blob = (PAGES / (r["source"] + ".png")).read_bytes()
        assert digest(blob) == r["source"]
        with Image.open(BytesIO(blob)) as im:
            assert im.mode == "L" and not im.info and size_ok(*im.size)
            yield r, im.copy()


def main():
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QT_VERSION_STR

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    cg = cpu()
    start = time.perf_counter()
    if MANIFEST.exists():
        raise FileExistsError(MANIFEST)
    if sha(PUBLIC / "plan.md") != PLAN or sha(PUBLIC / "material.md") != RULES:
        raise ValueError("study changed")
    PAGES.mkdir(parents=True, exist_ok=True)
    pages = []
    labels = []
    works = {}
    count = {}
    verify_earlier(PRIOR)
    old = {d["raster"] for r in read(RECORD) + read(EARLIER) for d in r["drawings"]}
    added = set()
    for n in BOOKS:
        book = Work(n)
        cases = list(book.material())
        stats = Counter()
        for row in cases:
            serif, locations = reflow(book, row, FACE, 32)
            other, sans = reflow(book, row, "DejaVu Sans", 25)
            frames = [
                (serif, locations),
                (other, sans),
                (np.where(serif < 180, 0, 255).astype("u1"), locations),
            ]
            for v, (a, rects) in zip(VIEWS, frames, strict=True):
                d = copy.deepcopy(row)
                assert len(rects) == len(d["drawings"]) and size_ok(a.shape[1], a.shape[0])
                data = png(Image.fromarray(a))
                k = digest(data)
                (PAGES / (k + ".png")).write_bytes(data)
                entry = dict(id=len(pages), source=k)
                pages.append(entry)
                targets = []
                marked = []
                for slot, rect in zip(d["drawings"], rects, strict=True):
                    x, y, r, b = rect
                    slot["placed"] = raster(a[y:b, x:r])
                    if not slot["included"]:
                        stats[v + "_excluded"] += 1
                        continue
                    truth = tight(a, rect)
                    if not truth:
                        stats[v + "_invisible"] += 1
                        if v == VIEWS[0]:
                            raise ValueError("invisible original")
                        continue
                    if v == VIEWS[0]:
                        added.add(slot["raster"])
                    targets.append(truth)
                    marked.append(rect)
                labels.append(
                    dict(
                        **d,
                        **entry,
                        view=v,
                        group=str(n),
                        split="outside",
                        gold=targets,
                        rects=marked,
                        all_rects=rects,
                        width=a.shape[1],
                        height=a.shape[0],
                    )
                )
                stats[v + "_pictures"] += len(targets)
                stats[v + ("_positive" if targets else "_negative")] += 1
                stats[v + "_pixels"] += int(a.size)
                stats[v + "_letters"] += row["letters"]
        _, media = urls(n)
        works[n] = dict(
            title_url="https://www.gutenberg.org/ebooks/" + str(n),
            html=sha(book.html),
            mirror=media,
            files=book.files,
            counts=dict(stats),
        )
        print(n, len(cases), stats["serif_pictures"], flush=True)
    for view in VIEWS:
        rows = [r for r in labels if r["view"] == view]
        count[view] = dict(
            paragraphs=len(rows),
            positive=sum(bool(r["gold"]) for r in rows),
            marks=sum(len(r["gold"]) for r in rows),
            groups=len(set(r["book"] for r in rows if r["gold"])),
        )
    assert len(pages) == 486 and count["serif"] == dict(paragraphs=162, positive=81, marks=125, groups=7)
    assert len(added - old) >= 32
    write(HEADER, pages)
    write(TARGET, labels)
    assert app
    write(
        MANIFEST,
        dict(
            total=len(pages),
            works=works,
            plan=PLAN,
            material=RULES,
            views=VIEWS,
            inputs=sha(HEADER),
            placement=sha(TARGET),
            sources=pins(),
            qt=QT_VERSION_STR,
            counts=count,
            old=sha(RECORD),
            earlier=PRIOR,
            book_shared=len(old & added),
            distinct_original=len(added),
            distinct_unshared=len(added - old),
            fonts={
                f: sha(FONTROOT / "truetype" / f)
                for f in ["liberation/LiberationSerif-Regular.ttf", "dejavu/DejaVuSans.ttf"]
            },
            resources=receipt(cg, start),
        ),
    )
    pin = sha(MANIFEST)
    assert sum(1 for _ in inputs(pin)) == len(labels)
    print("sealed", pin, count, len(added), len(old & added), flush=True)


if __name__ == "__main__":
    main()
