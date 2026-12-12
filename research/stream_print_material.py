"""Sealed, paragraph-level images for independent inline tests on early works."""

from __future__ import annotations
from collections import Counter
import hashlib
from io import BytesIO
import os
import re
import time

import bs4
from bs4 import BeautifulSoup, Comment, NavigableString
import numpy as np
from PIL import Image
from radial.stream_folio import size_ok, png
from research.stream_inline_material import digest, qualifies, reflow, tight
from research.stream_legend import sha, read, write, ROOT, FONTROOT
from research.train_stream_print import PUBLIC, REGISTERED

SRC = ROOT / "inline-pages"
LIST = (45229, 48649, 51422, 57540, 67687, 76000)
INFO = PUBLIC / "sources.json"
HEADER = SRC / "pages.json"
RECORD = SRC / "material.json"
ALIEN = SRC / "pixels"
MIRROR = "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/"
FACE = "Liberation Serif"


def raster(a):
    return hashlib.sha256(a.tobytes() + np.asarray(a.shape, "<u4").tobytes()).hexdigest()


def urls(n):
    key = str(n)
    place = MIRROR + "/".join(key[:-1]) + "/" + key + "/" + key + "-h/"
    return place + key + "-h.htm", place


class Source:
    def __init__(self, n):
        self.id = str(n)
        self.data = SRC / self.id
        self.html = SRC / (self.id + "-h.htm")
        self.files = {}

    def read(self, addr):
        if not re.fullmatch(r"images/[-a-z0-9A-Z_]+\.[a-zA-Z]+", addr):
            raise ValueError("external file")
        value = (self.data / addr).read_bytes()
        self.files[addr] = digest(value)
        return value

    def material(self):
        doc = BeautifulSoup(self.html.read_text(), "lxml")
        pos = []
        neg = []
        for i, p in enumerate(doc.select("p")):
            if p.img is not None and len(p.get_text(strip=True)) < 20:
                continue
            text = []
            images = []
            for child in p.descendants:
                if isinstance(child, Comment):
                    continue
                if isinstance(child, NavigableString):
                    if "\ufffc" in child:
                        raise ValueError("unexpected picture code")
                    text.append(str(child))
                elif child.name == "img":
                    name = child["src"]
                    payload = self.read(name)
                    with Image.open(BytesIO(payload)) as pic:
                        bg = Image.new("RGB", pic.size, "white")
                        rgba = pic.convert("RGBA")
                        bg.paste(rgba, mask=rgba.getchannel("A"))
                        identity = raster(np.array(bg.convert("L")))
                        images.append(
                            dict(
                                addr=name,
                                size=list(pic.size),
                                included=qualifies(*pic.size),
                                content=self.files[name],
                                raster=identity,
                            )
                        )
                    text.append("\ufffc")
                elif child.name == "br":
                    text.append(" ")
            body = re.sub(r"\s+", " ", "".join(text)).strip()
            n = len(re.sub(r"[\s\ufffc]", "", body))
            d = dict(book=self.id, paragraph=i, letters=n, text=body, drawings=images)
            if any(x["included"] for x in images):
                pos.append(d)
            elif not images and n:
                neg.append(d)
        for idx, item in enumerate(pos):
            control = min(
                neg,
                key=lambda x: (
                    abs(x["letters"] - item["letters"]),
                    abs(x["paragraph"] - item["paragraph"]),
                    x["paragraph"],
                ),
            )
            neg.remove(control)
            for v in item, control:
                yield dict(v, pair=idx)


def inputs(pin):
    if not pin or sha(INFO) != pin:
        raise ValueError("wrong page roster")
    proof = read(INFO)
    if (
        sha(HEADER) != proof["address_file"]
        or sha(RECORD) != proof["reference_file"]
        or sha(PUBLIC / "plan.md") != REGISTERED
        or sha(__file__) != proof["prep"]
    ):
        raise ValueError("changed inputs")
    order = read(HEADER)
    assert len(order) == proof["counts"]["pages"]
    for i, addr in enumerate(order):
        assert addr["id"] == i and set(addr) == {"source", "id"}
        data = (ALIEN / (addr["source"] + ".png")).read_bytes()
        assert digest(data) == addr["source"]
        with Image.open(BytesIO(data)) as im:
            assert im.mode == "L" and not im.info and size_ok(*im.size)
            yield addr, im.copy()


def main():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QT_VERSION_STR
    from research.emit_stream_inline import cpu, receipt

    cg = cpu()
    start = time.perf_counter()
    app = QApplication([])
    if INFO.exists():
        raise FileExistsError(INFO)
    if sha(PUBLIC / "plan.md") != REGISTERED:
        raise ValueError("changed qualification rules")
    ALIEN.mkdir(exist_ok=True)
    pages = []
    cases = []
    counts = Counter()
    data = {}
    originals = set()
    for i in LIST:
        book = Source(i)
        stats = Counter()
        for row in book.material():
            a, rects = reflow(book, row, FACE, 32)
            assert len(rects) == len(row["drawings"]) and size_ok(*a.shape)
            blob = png(Image.fromarray(a))
            pin = digest(blob)
            (ALIEN / (pin + ".png")).write_bytes(blob)
            addr = dict(id=len(pages), source=pin)
            pages.append(addr)
            targets = []
            witnesses = []
            for image, rect in zip(row["drawings"], rects, strict=True):
                x, y, r, b = rect
                image["placed"] = raster(a[y:b, x:r])
                if not image["included"]:
                    stats["distractors"] += 1
                    continue
                originals.add(image["raster"])
                truth = tight(a, rect)
                if not truth:
                    raise ValueError("invisible reference")
                targets.append(truth)
                witnesses.append(rect)
            stats["pages"] += 1
            stats["positive" if targets else "negative"] += 1
            stats["pictures"] += len(targets)
            stats["letters"] += row["letters"]
            stats["pixels"] += int(a.size)
            cases.append(
                dict(
                    **row,
                    **addr,
                    gold=targets,
                    rects=witnesses,
                    all_rects=rects,
                    width=a.shape[1],
                    height=a.shape[0],
                )
            )
        address, folder = urls(i)
        data[str(i)] = dict(
            original=address, media=folder, html=sha(book.html), files=book.files, stats=dict(stats)
        )
        counts.update(stats)
        print(i, stats, flush=True)
    assert counts["positive"] == counts["negative"] and len(cases) == counts["pages"]
    write(HEADER, pages)
    write(RECORD, cases)
    write(
        INFO,
        dict(
            books=data,
            counts=dict(counts),
            order=list(LIST),
            distinct=len(originals),
            shape=[max(i["height"] for i in cases), max(i["width"] for i in cases)],
            font=FACE,
            font_sha256=sha(FONTROOT / "truetype/liberation/LiberationSerif-Regular.ttf"),
            session=bool(app),
            bs4=bs4.__version__,
            qt=QT_VERSION_STR,
            address_file=sha(HEADER),
            reference_file=sha(RECORD),
            plan=REGISTERED,
            prep=sha(__file__),
            reflow=sha("research/stream_inline_material.py"),
            cost=receipt(cg, start),
        ),
    )
    assert sum(1 for _ in inputs(sha(INFO))) == len(pages)
    print("terminal", sha(INFO), dict(counts), len(originals), flush=True)


if __name__ == "__main__":
    main()
