"""Open the earlier and public directories from their own immutable addresses."""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import zlib

from PIL import Image

from research import chronicle_requests as corp, chronicle_sources as src, render_chronicle as plates
from radial import form_ink as ink, form_reader as reader
from radial.stream_folio import Folio

PERMUTATIONS = {
    "original": tuple(range(6)),
    "rotate": (1, 2, 3, 4, 5, 0),
}
INTAKE = ("serif", "sans", "mixed")
OLD = ("legacy", "direct")
VIEWS = ("original", "rotate", "payload", "erase", "erase_subject")
STEP = 64


class Images:
    def __init__(self, old):
        self.old = old

    @lru_cache(maxsize=4096)
    def bytes(self, key):
        if key in self.old:
            return zlib.decompress(self.old[key])
        return plates.png(key)

    @lru_cache(maxsize=2048)
    def cell(self, key):
        return ink.addressed_picture(self.bytes(key))


def earlier(meta):
    corp.assert_hash(corp.EDITION, meta["sha256"])
    corp.assert_hash(corp.PLATES, meta["tiles"])
    bank = {}
    by_sha = {}
    out = []
    with corp.PLATES.open("rb") as fp:
        for e in src.unpack(corp.EDITION):
            a = []
            for key in ink.NAMES:
                x = e["slots"].get(key)
                if x is None:
                    a.append(None)
                    continue
                if x["sha"] not in by_sha:
                    side = {128: 32, 512: 64}[x["size"]]
                    fp.seek(x["offset"])
                    raw = fp.read(x["size"])
                    if src.sha(raw) != x["sha"]:
                        raise ValueError("Wrong archived image")
                    pic = Image.frombytes("1", (side, side), bytes(v ^ 255 for v in raw))
                    dest = BytesIO()
                    pic.save(dest, format="PNG")
                    raw_png = dest.getvalue()
                    h = src.sha(raw_png)
                    by_sha[x["sha"]] = h
                    bank[h] = zlib.compress(raw_png, 1)
                a.append(by_sha[x["sha"]])
            out.append(dict(head=e["head"], addresses=a))
    return out, bank


def board_op(entries):
    return {k: i for i, x in enumerate(entries) for k in (x["head"], *x.get("aliases", ()))}


class Books:
    def __init__(self, meta, archive=True):
        self.meta = meta
        self.pages = reader.public_entries(plates.frozen(meta["plates"]))
        if archive:
            self.earlier, old = earlier(meta["legacy"])
        else:
            self.earlier, old = None, {}
        self.images = Images(old)
        self.places = {False: board_op(self.pages), True: board_op(self.earlier or [])}
        self.common = {}

    def page(self, old, face, move):
        i = int(face == "sans")
        if (old, i) not in self.common:
            self.common[old, i] = reader.layout(self.earlier if old else self.pages, i)
        ordinary = self.common[old, i]
        return ordinary.shuffle(PERMUTATIONS["rotate"]) if move == "rotate" else ordinary

    def teacher(self, case):
        name = case["question"][case["at"]]
        return self.places[case["split"] in OLD].get(name)

    def change(self, case):
        row = self.teacher(case)
        pages = self.pages
        for j in case["request"]:
            original = pages[row]["addresses"][j]
            if original is None:
                continue
            for offset in range(1, len(pages)):
                u = (row + offset) % len(pages)
                replace = pages[u]["addresses"][j]
                if replace and replace != original:
                    return (row, j, u, replace)
            raise ValueError("No donor")
        return None


def groups(books, rows, *, with_padding=False):
    """Use the same batch boundaries for original and permuted questions."""
    for face in INTAKE:
        for old in (False, True):
            for view in VIEWS:
                if old and (face != "serif" or view != "original"):
                    continue
                if face == "mixed" and view != "original":
                    continue
                data = []
                for row in rows:
                    section = row["split"]
                    if (section in OLD) != old:
                        continue
                    if section in ("switch", "simplified") and (face != "serif" or view != "original"):
                        continue
                    if section == "absent" and view != "original":
                        continue
                    if not with_padding and view == "payload" and books.change(row) is None:
                        continue
                    data.append(row)
                if data:
                    data.sort(key=lambda r: (len(r["question"]), r["id"]))
                    for public in (True, False):
                        cohort = [v for v in data if (v["split"] == "page") == public]
                        if cohort:
                            yield face, view, old, cohort


def batches(rows):
    for i in range(0, len(rows), STEP):
        yield rows[i : i + STEP]


@lru_cache(maxsize=32768)
def title(cell):
    return ink.as_glyph(cell)


def pictured(case, face, view):
    question = case["question"]
    zero = bytes(1024)
    if view == "erase":
        raw = (zero,) * len(question)
    else:
        raw = tuple(
            zero
            if view == "erase_subject" and i == case["at"]
            else ink.print_cell(c, int(face != "serif"))
            for i, c in enumerate(question)
        )
    return raw, Folio(tuple(title(c) for c in raw))


def presentation(row):
    if row["view"] == "rotate":
        return PERMUTATIONS["rotate"]
    return PERMUTATIONS["original"]


def identifier(face, view, case):
    return face + "/" + view + "/" + case["id"]


def file_paths():
    return (
        Path("radial/form_reader.py"),
        Path("radial/form_order.py"),
        Path("radial/form_ink.py"),
        Path("radial/form_selector.py"),
        Path("radial/stream_folio.py"),
        Path(__file__),
    )
