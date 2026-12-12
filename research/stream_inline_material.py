"""Blind inline-art measurements. Keep all page-level artifacts private."""

from __future__ import annotations
from collections import defaultdict
import hashlib
from io import BytesIO
import os
from pathlib import Path
import posixpath as paths
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial.stream_folio import Glyph, png, size_ok
from research.stream_legend import ROOT, EVIDENCE, sha, read, write

LOCAL = ROOT / "inline"
PUBLIC = EVIDENCE / "inline"
BOOK = Path.home() / "Downloads/甲骨文小字典.epub"
PLAN = "d8d70ec00e07fa2beddd5095333eedd94eb63fd76d7ea2eb0dc5cf99f8cf1ac6"
SOURCE = "b009a5befba536b08de971726aa498aba0952e9a900ee0897a9888c7deb086c0"
VIEWS = ("flow", "binary", "other")
ALT = "AR PL UMing CN"
SANS = "Noto Sans CJK SC"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def qualifies(w, h):
    return max(w, h) <= 88 and h > 0 and 0.25 < w / h < 3


def enclosure(m):
    y, x = np.where(m)
    if not len(x):
        return None
    return list(map(int, (x.min(), y.min(), x.max() + 1, y.max() + 1)))


def tight(a, box):
    x, y, r, b = box
    q = enclosure(a[y:b, x:r] < 180)
    return [x + q[0], y + q[1], x + q[2], y + q[3]] if q else None


def components(rows):
    clusters = {}
    membership = defaultdict(set)
    for j, r in enumerate(rows):
        for g in r["drawings"]:
            for k in ("file", "raster"):
                membership[(k, g[k])].add(j)
    for j, r in enumerate(rows):
        if j in clusters:
            continue
        links, pending = set(), [j]
        while pending:
            b = pending.pop()
            if b in links:
                continue
            links.add(b)
            for pic in rows[b]["drawings"]:
                for k in ("file", "raster"):
                    pending.extend(membership[(k, pic[k])] - links)
        label = min(g["raster"] for i in links for g in rows[i]["drawings"])
        code = digest(("inline-proof/" + label).encode())
        for i in links:
            clusters[i] = code
            rows[i].update(group=code, split="dev" if int(code[:2], 16) < 52 else "test")


def original_paragraphs(z, exposed):
    from bs4 import BeautifulSoup, NavigableString, Comment
    from bs4 import XMLParsedAsHTMLWarning
    import warnings

    opf = BeautifulSoup(z.read("META-INF/container.xml"), "xml").rootfile["full-path"]
    spine = BeautifulSoup(z.read(opf), "xml")
    files = {i["id"]: i["href"] for i in spine.manifest.find_all("item")}
    pos = []
    neg = []
    for i, ref in enumerate(spine.spine.find_all("itemref")):
        html = paths.normpath(paths.join(paths.dirname(opf), files[ref["idref"]]))
        data = z.read(html)
        soup = BeautifulSoup(data, "xml")
        blocks = soup.find_all(["h1", "h2", "h3", "p"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
            old = BeautifulSoup(data, "html.parser").find_all(["h1", "h2", "h3", "p"])
        assert [b.name for b in old] == [b.name for b in blocks]
        for j, node in enumerate(blocks):
            if node.name != "p":
                continue
            atoms = []
            visuals = []
            for child in node.descendants:
                if isinstance(child, Comment):
                    continue
                if isinstance(child, NavigableString):
                    if "\ufffc" in str(child):
                        raise ValueError("ambiguous object escape")
                    atoms.append(str(child))
                elif child.name == "img":
                    addr = paths.normpath(paths.join(paths.dirname(html), child["src"]))
                    raw = z.read(addr)
                    with Image.open(BytesIO(raw)) as obj:
                        visuals.append(
                            dict(
                                addr=addr,
                                file=digest(raw),
                                raster=Glyph.from_image(obj).digest,
                                size=list(obj.size),
                            )
                        )
                    atoms.append("\ufffc")
                elif child.name == "br":
                    atoms.append(" ")
            text = re.sub(r"\s+", " ", "".join(atoms)).strip()
            n = len(re.sub("[\\s\ufffc]", "", text))
            if n < 8 or not all(qualifies(*g["size"]) for g in visuals):
                continue
            loc = f"{html}#block-{j}"
            training = loc in exposed
            if training:
                assert " ".join(old[j].get_text(" ", strip=True).split()) == exposed[loc]
            (pos if visuals else neg).append(
                dict(
                    chapter=i,
                    block=j,
                    locator=loc,
                    letters=n,
                    text=text,
                    drawings=visuals,
                    library_text_address=training,
                )
            )
    components(pos)
    rows = []
    for k, r in enumerate(pos):
        alt = min(
            neg,
            key=lambda x: (
                abs(x["chapter"] - r["chapter"]),
                abs(x["letters"] - r["letters"]),
                x["chapter"],
                x["block"],
            ),
        )
        neg.remove(alt)
        alt.update(group=r["group"], split=r["split"])
        rows.extend([dict(x, pair=k) for x in (r, alt)])
    return rows


def reflow(z, row, font, columns):
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QUrl, Qt
    from PyQt5.QtGui import (
        QFont,
        QFontInfo,
        QTextDocument,
        QTextCursor,
        QTextImageFormat,
        QImage,
        QPainter,
        QColor,
    )

    assert QApplication.instance()
    face = QFont(font)
    face.setPixelSize(32)
    assert QFontInfo(face).family() == font

    def paint(mark):
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(face)
        doc.setTextWidth(32 * columns)
        cur = QTextCursor(doc)
        for j, text in enumerate(row["text"].split("\ufffc")):
            if j:
                source = row["drawings"][j - 1]
                w, h = source["size"]
                url = QUrl("object:/" + str(j))
                if mark:
                    im = QImage(w, h, QImage.Format_RGB32)
                    im.fill(QColor(255, 0, j))
                else:
                    im = QImage.fromData(z.read(source["addr"]))
                assert not im.isNull() and (im.width(), im.height()) == (w, h)
                doc.addResource(QTextDocument.ImageResource, url, im)
                tag = QTextImageFormat()
                tag.setWidth(w * 32 / h)
                tag.setHeight(32.0)
                tag.setName(url.toString())
                cur.insertImage(tag)
            cur.insertText(text)
        w, h = doc.size().toSize().width(), doc.size().toSize().height()
        out = QImage(w + 16, h + 16, QImage.Format_RGB888)
        out.fill(Qt.white)
        p = QPainter(out)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.translate(8, 8)
        doc.drawContents(p)
        p.end()
        buf = out.bits()
        buf.setsize(out.sizeInBytes())
        return (
            np.frombuffer(buf, np.uint8)
            .reshape(out.height(), out.bytesPerLine())[:, : 3 * out.width()]
            .reshape(out.height(), out.width(), 3)
            .copy()
        )

    rgb = paint(False)
    witness = paint(True)
    a = np.asarray(Image.fromarray(rgb).convert("L"))
    allowed = np.zeros(a.shape, bool)
    rects = []
    for k in range(1, len(row["drawings"]) + 1):
        col = np.all(witness == [255, 0, k], axis=2)
        x, y, r, b = enclosure(col)
        assert col[y:b, x:r].all() and b - y in (31, 32, 33)
        allowed |= col
        rects.append([x, y, r, b])
    assert np.array_equal(witness[~allowed], rgb[~allowed])
    return a, rects


def pages():
    import fitz

    pos = {}
    neg = []
    with fitz.open(BOOK) as book:
        book.layout(width=480, height=640, fontsize=16)
        for i, page in enumerate(book):
            blocks = page.get_text("dict")["blocks"]
            images = [b for b in blocks if b["type"] == 1]
            small = [b for b in images if qualifies(b["width"], b["height"])]
            if small:
                pos[i] = small, len(images) - len(small)
            elif not images and page.get_text().strip():
                neg.append(i)
        for k, (i, (blocks, n)) in enumerate(pos.items()):
            other = min(neg, key=lambda j: (abs(j - i), j))
            neg.remove(other)
            for j in [i, other]:
                p = book[j]
                pm = p.get_pixmap(matrix=fitz.Matrix(2, 2), colorspace=fitz.csGRAY)
                pix = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width)
                boxes = []
                drawings = []
                if i == j:
                    for b in blocks:
                        rect = (fitz.Rect(b["bbox"]) * 2).irect & pm.irect
                        if rect.is_empty:
                            raise ValueError("invisible native rectangle")
                        boxes.append(list(rect))
                        drawings.append(
                            {
                                "bbox": list(b["bbox"]),
                                "file": digest(b["image"]),
                                "size": [b["width"], b["height"]],
                            }
                        )
                yield (
                    pix,
                    boxes,
                    dict(
                        split="direct",
                        group="page-" + str(i),
                        pair=k,
                        page=j,
                        drawings=drawings,
                        other_images=n if i == j else 0,
                    ),
                )


def build():
    import fitz
    import gzip
    import orjson

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QT_VERSION_STR

    app = QApplication([])
    if sha(BOOK) != SOURCE or sha(PUBLIC / "plan.md") != PLAN:
        raise ValueError("source changed")
    dest = LOCAL / "pictures"
    dest.mkdir(parents=True, exist_ok=True)
    seals = PUBLIC / "sources.json"
    if seals.exists():
        raise FileExistsError(seals)

    def flow(rows, z):
        for row in rows:
            a, rects = reflow(z, row, SANS, 24)
            yield "flow", a, rects, row
            yield "binary", np.where(a < 180, 0, 255).astype("u1"), rects, row
            a, rects = reflow(z, row, ALT, 19)
            yield "other", a, rects, row

    refs = defaultdict(list)
    exposed = {}
    training = ROOT / "library/fit.jsonl.gz"
    with gzip.open(training, "rb") as f:
        for line in f:
            if b'"oracle-epub"' in line:
                rec = orjson.loads(line)
                if rec["source"] == "oracle-epub":
                    exposed[rec["loc"]] = rec["fields"]["paragraph"]

    def save(view, a, rects, meta):
        assert a.ndim == 2 and size_ok(*a.shape)
        blob = png(Image.fromarray(a))
        s = digest(blob)
        (dest / (s + ".png")).write_bytes(blob)
        gold = [tight(a, b) for b in rects]
        assert len(gold) == len(meta["drawings"])
        record = dict(
            **meta, view=view, width=a.shape[1], height=a.shape[0], source=s, gold=gold, rects=rects
        )
        subset = "calibration" if record["split"] == "dev" and view == "flow" else "evaluation"
        refs[subset].append(record)

    with ZipFile(BOOK) as z:
        rows = original_paragraphs(z, exposed)
        for v, a, b, meta in flow(rows, z):
            save(v, a, b, meta)
    for a, b, meta in pages():
        save("direct", a, b, meta)
    stats = {}
    for part in ("dev", "test", "direct"):
        group = [
            r
            for pack in refs.values()
            for r in pack
            if r["view"] in ("direct", "flow") and r["split"] == part
        ]
        positives = [r for r in group if r["gold"]]
        stats[part] = dict(
            pairs=len(positives),
            groups=len(set(r["group"] for r in group)),
            marks=sum(len(r["gold"]) for r in group),
            invisible=sum(g is None for r in group for g in r["gold"]),
            distinct=len({g.get("raster", g["file"]) for r in group for g in r["drawings"]}),
            other_pictures=sum(r.get("other_images", 0) for r in group),
            largest=max(r["width"] * r["height"] for r in group),
        )
        if part != "direct":
            stats[part].update(
                training_text_address_positive=sum(r["library_text_address"] for r in positives),
                training_text_address_negative=sum(
                    r["library_text_address"] for r in group if not r["gold"]
                ),
            )
    files = {}
    for name, values in refs.items():
        # Shuffled opaque positions. No visible labels or source paths enter inference.
        ordered = sorted(values, key=lambda r: digest(("appearance/" + r["source"]).encode()))
        for i, r in enumerate(ordered):
            r["id"] = i
        for file, bundle in (
            (name + ".json", ordered),
            (name + ".sources.json", [{k: r[k] for k in ("id", "source")} for r in ordered]),
        ):
            write(LOCAL / file, bundle)
            files[file] = sha(LOCAL / file)
    usable = stats["test"]["marks"] >= 32 and stats["test"]["groups"] >= 20
    data = dict(
        plan=PLAN,
        source=SOURCE,
        code=sha(__file__),
        library_fit=sha(training),
        qt=QT_VERSION_STR,
        mupdf=fitz.version[1],
        stats=stats,
        counts={k: len(v) for k, v in refs.items()},
        files=files,
        independent_count_gate=usable,
        condition_fonts=[SANS, ALT],
        session=bool(app),
    )
    write(seals, data)
    print(sha(seals), data["counts"], stats, flush=True)


def source_data(pin):
    p = PUBLIC / "sources.json"
    if sha(p) != pin:
        raise ValueError("wrong inline roster")
    meta = read(p)
    if meta["plan"] != PLAN or meta["source"] != SOURCE or sha(__file__) != meta["code"]:
        raise ValueError("preparation drift")
    return meta


def inputs(pin, name):
    meta = source_data(pin)
    if name not in ("calibration", "evaluation"):
        raise ValueError(name)
    path = LOCAL / (name + ".sources.json")
    if sha(path) != meta["files"][path.name]:
        raise ValueError("input drift")
    for i, r in enumerate(read(path)):
        assert i == r["id"] and set(r) == {"id", "source"}
        blob = (LOCAL / "pictures" / (r["source"] + ".png")).read_bytes()
        if digest(blob) != r["source"]:
            raise ValueError("corrupt inline picture")
        with Image.open(BytesIO(blob)) as im:
            assert not im.info and im.mode == "L"
            yield r, im.copy()


if __name__ == "__main__":
    build()
