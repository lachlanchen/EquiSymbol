"""Assemble untranscribed observations and reference sheets, with the key in a separate file."""

from __future__ import annotations

from collections import defaultdict, Counter
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from research import chronicle_requests as corp, form_catalogues as catalog, chronicle_sources as files
from research.render_chronicle import read_unihan
from radial.stream_shelf import file_hash
from radial import form_ink as ink
from radial.stream_folio import Glyph, png

PUBLIC = corp.PUBLIC / "camera"
LOCAL = corp.HERE / "camera"
PROTOCOL = "1fc7488b9c921841175dddb861f6a555bed391d8c8fd62bdbb74ab3ece8004e1"
RECEIPT = PUBLIC / "sources.json"
ADDRESS = LOCAL / "sources.json"
PICTURES = LOCAL / "camera.zip"
KEY = LOCAL / "teacher.json"
STAGES = (0, 1, 4)
TYPES = (
    "typed",
    "title_recapture",
    "art",
    "art_recapture",
    "second",
    "other",
    "missing_title",
    "missing_art",
)


def hash_text(value):
    return files.sha(value.encode())


def photo(g):
    """Fixed simulated acquisition. Keep source raster, antialiasing and full extent."""
    im = g.original()
    paper = Image.new("L", im.size, 255)
    paper.paste(im.convert("L"), mask=im.getchannel("A"))
    w, h = paper.size
    small = paper.resize((round(0.85 * w), round(0.96 * h)), Image.Resampling.LANCZOS)
    # Four gray pixels, then a six-pixel white outer margin on every side.
    gray = ImageOps.expand(small, border=4, fill=232)
    white = ImageOps.expand(gray, border=6, fill=255)
    camera = white.rotate(-2, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=255).filter(
        ImageFilter.GaussianBlur(0.65)
    )
    file = BytesIO()
    camera.save(file, format="JPEG", quality=65)
    return Glyph.from_image(Image.open(BytesIO(file.getvalue())))


def tight(g):
    out = Image.new("L", (g.width, g.height), 255)
    img = g.original()
    out.paste(img.convert("L"), mask=img.getchannel("A"))
    positive = ImageOps.invert(out)
    box = positive.point(lambda v: 255 if v > 68 else 0).getbbox()
    if not box:
        return np.zeros(48 * 48, np.float64)
    tile = ImageOps.pad(positive.crop(box), (48, 48), method=Image.Resampling.LANCZOS, color=0)
    a = np.array(tile, dtype=np.float64).ravel()
    return a / max(1.0, np.linalg.norm(a))


def printed(name, face=0):
    return ink.as_glyph(ink.print_cell(name, face))


class Bank:
    def __init__(self, out):
        self.out = out
        self.seen = set()

    def note(self, g):
        h = g.digest
        if h not in self.seen:
            self.out.writestr(ZipInfo(h + ".png"), png(g.original()))
            self.seen.add(h)
        return h


def enroll(books, bank):
    groups = []
    records = {}
    count = Counter()
    for p in books.pages:
        page = []
        name = p["head"]
        for x in [name, *p["aliases"]]:
            try:
                mark = printed(x)
            except ValueError:
                count["unprinted"] += 1
                continue
            page.append((bank.note(mark), "head" if x == name else "alias"))
        for i, h in enumerate(p["addresses"]):
            if h:
                page.append((bank.note(books.images.cell(h)), ink.NAMES[i]))
        assert page
        page.sort()
        group = hash_text("".join(h for h, _ in page))
        groups.append((group, name, page))
    # Equal collections of cells are tied independently of the text name.
    groups.sort(key=lambda g: g[0])
    owner = defaultdict(set)
    board = []
    for j, (h, name, page) in enumerate(groups):
        for k, kind in page:
            owner[k].add(j)
            count[kind] += 1
        board.append([k for k, _ in page])
        records[name] = dict(row=j, types=[kind for _, kind in page], sha=h)
    return (
        board,
        records,
        dict(marks=count, cross_row_images=sum(len(v) > 1 for v in owner.values()), distinct=len(owner)),
    )


def observations(books, records):
    pages = {p["head"]: p for p in books.pages}
    for q in books.meta["public"]:
        if q["split"] != "page" or q["kind"] != "bare":
            continue
        head = q["question"]
        p = pages[head]
        j = next(i for i in STAGES if p["addresses"][i])
        g = printed(head)
        art = books.images.cell(p["addresses"][j])
        for group, picture in (
            ("typed", g),
            ("title_recapture", photo(g)),
            ("art", art),
            ("art_recapture", photo(art)),
            ("second", printed(head, 1)),
        ):
            yield (
                picture,
                dict(
                    group=group,
                    head=head,
                    family=head,
                    goal=records[head]["row"],
                    rank=q["rank"],
                    stage=ink.NAMES[j] if "art" in group else "head",
                ),
            )

    for old in books.earlier:
        head = old["head"]
        if head not in pages:
            continue
        page = pages[head]
        gold = records[head]["row"]
        ref = [books.images.cell(h) for h in page["addresses"] if h]
        for j in STAGES:
            if old["addresses"][j] and page["addresses"][j]:
                g = books.images.cell(old["addresses"][j])
                a = tight(g)
                same = any(g.digest == v.digest for v in ref)
                correlation = max(float(a @ tight(v)) for v in ref)
                yield (
                    g,
                    dict(
                        head=head,
                        family=head,
                        group="other",
                        goal=gold,
                        stage=ink.NAMES[j],
                        same=same,
                        central=correlation,
                        near=correlation >= 0.98,
                        source=old["slots"][ink.NAMES[j]]["source"],
                    ),
                )


def negatives(books, stats):
    u, _ = read_unihan()
    active = {c for p in books.pages for c in [p["head"], *p["aliases"]]}
    blocked = set(active)
    for c, row in u.items():
        targets = set(row.get("kTraditionalVariant", []) + row.get("kSimplifiedVariant", []))
        if c in active:
            blocked.update(targets)
        if targets & active:
            blocked.add(c)
    blocked.update(
        v["question"] for v in books.meta["public"] if v["kind"] == "bare" and v["split"] == "absent"
    )
    already = set()
    admitted = 0
    candidates = sorted(books.earlier, key=lambda p: hash_text("unmatched-illustration-1/" + p["head"]))
    for p in candidates:
        if admitted >= 1024:
            break
        c = p["head"]
        if c in blocked or corp.prior(c):
            continue
        j = next((j for j in STAGES if p["addresses"][j]), None)
        if j is None:
            continue
        try:
            g = printed(c, 1)
        except ValueError:
            continue
        a = books.images.cell(p["addresses"][j])
        if a.digest in already or g.digest in already:
            stats["negative_duplicate_skips"] += 1
            continue
        already.update((g.digest, a.digest))
        for group, v in (("missing_title", g), ("missing_art", a)):
            yield (
                v,
                dict(
                    group=group,
                    family=c,
                    head=c,
                    goal=None,
                    rank=admitted,
                    calibration=admitted % 2 == 0,
                    stage=ink.NAMES[j] if group.endswith("_art") else "head",
                    source=p["slots"][ink.NAMES[j]]["source"] if group.endswith("_art") else "print",
                ),
            )
        admitted += 1


def frozen(pin, targets=False):
    corp.assert_hash(RECEIPT, pin)
    meta = src(RECEIPT)
    for p in (PICTURES, ADDRESS, Path(__file__), PUBLIC / "design.md", Path(catalog.__file__)):
        corp.assert_hash(p, meta["bindings"][p.name])
    data = src(ADDRESS)
    if not targets:
        return data
    corp.assert_hash(KEY, meta["bindings"][KEY.name])
    return data, src(KEY)


def src(path):
    return json.loads(path.read_bytes())


def glyph(z, key):
    g = Glyph.from_image(Image.open(BytesIO(z.read(key + ".png"))))
    if g.digest != key:
        raise ValueError("Different pixels")
    return g


def attach_origins(old, source):
    """Restore provenance on the private assessment side only."""
    for row, ref in zip(old, source, strict=True):
        if row["head"] != ref["head"] or len(row["addresses"]) != len(ink.NAMES):
            raise ValueError("Different private archive order")
        if {k for k, v in zip(ink.NAMES, row["addresses"]) if v} != set(ref["slots"]):
            raise ValueError("Different archived fields")
        if not all(
            x["c"] == ref["head"] and x["stage"] == k and x["source"] for k, x in ref["slots"].items()
        ):
            raise ValueError("Unexpected source address")
        row["slots"] = ref["slots"]


def create(reservation):
    start = perf_counter()
    corp.assert_hash(PUBLIC / "design.md", PROTOCOL)
    if not __debug__ or RECEIPT.exists() or LOCAL.exists():
        raise FileExistsError(LOCAL)
    meta = corp.held(reservation)
    books = catalog.Books(meta)
    corp.assert_hash(corp.EDITION, meta["legacy"]["sha256"])
    attach_origins(books.earlier, src(corp.EDITION))
    LOCAL.mkdir(parents=True)
    stats = Counter()
    with ZipFile(PICTURES, "x") as out:
        bank = Bank(out)
        table, records, index = enroll(books, bank)
        items = []
        enrolled = {h for v in table for h in v}
        for fn in (observations(books, records), negatives(books, stats)):
            for g, desc in fn:
                sig = bank.note(g)
                if desc["goal"] is None and sig in enrolled:
                    stats["negative_reference_collision"] += 1
                i = len(items)
                order = hash_text("camera-query/" + sig + "/" + str(i))
                items.append((order, sig, desc))
    items.sort()
    identities = Counter(v["group"] for _, _, v in items)
    with ZipFile(PICTURES) as z:
        for p in z.namelist():
            glyph(z, p[:-4])
        assert len(z.infolist()) == len(bank.seen)
    files.save(ADDRESS, dict(board=table, observations=[x[1] for x in items]))
    files.save(KEY, dict(queries=[x[2] for x in items], entries=records))
    detail = Counter((v["source"] + "-" + v["stage"]) for _, _, v in items if v["group"] == "other")
    real = {v["family"] for _, _, v in items if v["group"] == "other"}
    ready = len(real) >= 100 and identities["missing_title"] // 2 >= 100
    refs = {
        p.name: file_hash(p)
        for p in (KEY, PICTURES, ADDRESS, Path(__file__), PUBLIC / "design.md", Path(catalog.__file__))
    }
    info = dict(
        authorized=ready,
        reservation=reservation,
        bindings=refs,
        roster=identities,
        counts=index,
        n=len(items),
        distinct=len(bank.seen),
        pages=len(records),
        different=len(real),
        sources=detail,
        stats=stats,
        seconds=perf_counter() - start,
    )
    files.save(RECEIPT, info)
    print("sources", file_hash(RECEIPT), info, flush=True)


if __name__ == "__main__":
    create(sys.argv[1])
