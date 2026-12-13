"""Controlled reflow of whole held documents and independently wrapped learning text."""

from __future__ import annotations
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
import unicodedata

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from fontTools.ttLib import TTFont

from radial.stream_codec import StreamCodec, START, END
from radial.stream_flow import Line, vectors, LABELS
from research.stream_legend import EVIDENCE, ROOT, ASSETS, FONTROOT, sha, read

PLAN = "6e61f802b2b916c4f28f489c900bfa9f51e25d82a80f5b9adccea51f855393fb"
PUBLIC = EVIDENCE / "flow"
DEVICE = ROOT / "flow"
SOURCE = DEVICE / "material"
RECEIPT = PUBLIC / "material.json"
ARCHIVES = ROOT / "documents"
LEDGERS = EVIDENCE / "documents"
CODEC = ASSETS / "bytes.json"
SPEC = np.dtype([("off", "<u8"), ("family", "V16"), ("length", "<u4")])
COLLECTIONS = (
    "wikipedia-en",
    "wikipedia-zh",
    "early-books",
    "library",
    "stories",
    "fineweb",
    "more-wiki",
    "cosmopedia",
    "minimind",
    "csg",
    "more-csg",
    "textbooks",
    "finemath",
)
SEED = 247702
FONTS = tuple(
    FONTROOT / "opentype/noto" / f
    for f in ("NotoSansCJK-Regular.ttc", "NotoSerifCJK-Regular.ttc", "NotoSansCJK-DemiLight.ttc")
)


def bindings():
    files = [
        CODEC,
        PUBLIC / "design.md",
        __file__,
        "research/prepare_stream_flow.py",
        "radial/stream_codec.py",
        "radial/stream_flow.py",
        "research/prepare_stream_paper_questions.py",
        *FONTS,
        *(LEDGERS / (k + ".json") for k in COLLECTIONS),
    ]
    relative = {
        str(
            p.relative_to(Path.cwd()) if isinstance(p, Path) and p.is_relative_to(Path.cwd()) else p
        ): sha(p)
        for p in files
        if p != __file__
    }
    relative["research/stream_flow_material.py"] = sha(__file__)
    if not __debug__ or relative[str(PUBLIC / "design.md")] != PLAN:
        raise ValueError("Check preregistration")
    return relative


def h(text):
    return sha256(text.encode()).hexdigest()


def canonical(s):
    lines = [" ".join(row.split()) for row in s.splitlines()]
    return "\n".join(row for row in lines if row)


@lru_cache(1)
def codec():
    return StreamCodec.load(CODEC)


class Corpus:
    def __init__(self, group, split, *, verify=True):
        if split not in ("fit", "dev") or group not in COLLECTIONS:
            raise ValueError("Use the enrolled data")
        files = read(LEDGERS / (group + ".json"))
        assert files["codec"] == codec().sha
        f = ARCHIVES / group
        keys = [split + ext for ext in (".idx", ".u16")]
        if verify:
            for name in keys:
                assert sha(f / name) == files["files"][name]
        self.index = np.memmap(f / keys[0], SPEC, "r")
        self.data = np.memmap(f / keys[1], "<u2", "r")
        last = self.index[-1]
        assert int(last["off"]) + int(last["length"]) == len(self.data)
        self.count = len(self.index)

    def get(self, i, limit):
        v = self.index[i]
        off, n = int(v["off"]), int(v["length"])
        assert self.data[off] == START and self.data[off + n - 1] == END
        # A bounded prefix of complete codepoints. No attached document ID is part of the text.
        ids = self.data[off + 1 : off + 1 + min(n - 2, limit * 2)].tolist()
        x = codec().decode(ids, errors="ignore")
        return v["family"].tobytes().hex(), canonical(x[:limit])


@lru_cache(maxsize=32768)
def relative_width(c):
    if unicodedata.east_asian_width(c) in ("W", "F"):
        return 1.0
    return np.clip(advance(c), 0.20, 1.2).item()


@lru_cache(1)
def face():
    return ImageFont.truetype(str(FONTS[0]), 36, index=2, layout_engine=ImageFont.Layout.BASIC)


def advance(c):
    return face().getlength(c) / 36


def wrap(text, marks, limit, by_word=True):
    """Return a partition of the *visible* text plus one omitted separator per line."""
    pos = 0
    n = len(text)
    while pos < n:
        assert not text[pos].isspace()
        cursor = pos
        last = None
        w = 0.0
        while cursor < n and text[cursor] != "\n":
            if text[cursor] == " ":
                last = (cursor, w)
            dx = marks[cursor]
            if w + dx > limit:
                if last and (by_word or text[cursor] == " "):
                    cursor, w = last
                break
            w += dx
            cursor += 1
        if cursor == n or (cursor < n and text[cursor] == "\n"):
            end = cursor
            sep = "\n" if end < n else ""
        elif text[cursor] == " ":
            end = cursor
            sep = " "
        elif text[cursor - 1] == " ":
            end = cursor - 1
            w -= marks[end]
            sep = " "
        else:
            end = cursor
            sep = ""
        if end <= pos:
            raise ValueError("Width too narrow")
        yield text[pos:end], sep, w
        pos = end + len(sep)


def perturb(line, rng, p):
    s = list(line)
    if rng.random() < 0.08 and len(line) > 1:
        # Simulated error in an ordinary position. Never expose the wrap type here.
        i = rng.randrange(len(s))
        s[i] = rng.choice(("a", "之", " ", ",", "1", "%"))
    if p > 0:
        s = [v for v in s if v != " " or rng.random() >= p]
    return "".join(s) or "\ufffc"


def teach(text, seed):
    rng = Random(seed)
    width = rng.uniform(14, 54)
    typescale = rng.uniform(0.9, 1.1)
    advances = [relative_width(c) * typescale if not c.isspace() else 0.28 for c in text]
    word = rng.random() < 0.93
    leading = rng.uniform(1.17, 1.7)
    gap = rng.uniform(0.0, 1.0) if rng.random() < 0.7 else 0.0
    ind = rng.choice([0.0, 0.0, 0.0, 1.0, 2.0])
    lost = rng.choice([0.0, 0.0, 0.05, 0.2])
    y = rng.uniform(0.2, 3)
    x = rng.uniform(0.2, 3)
    paragraph = True
    rows = []
    labels = []
    for raw, sep, w in wrap(text, advances, width, word):
        start = x + (ind if paragraph else 0)
        pad = rng.uniform(-0.1, 0.28)
        size = rng.uniform(0.93, 1.39)
        box = (start - pad, y - 0.5 * size, start + w + pad, y + 0.5 * size)
        rows.append(Line(perturb(raw, rng, lost), box))
        labels.append(LABELS.index(sep))
        paragraph = sep == "\n"
        y += leading + (gap if paragraph else 0.0)
    return vectors(rows), labels[:-1]


class Press:
    def __init__(self, index, pt):
        self.index = index
        self.pt = pt
        file = FONTS[index]
        with TTFont(file, fontNumber=2, lazy=True) as face:
            self.support = {k for k, v in face.getBestCmap().items() if face.getGlyphID(v)}
        self.font = ImageFont.truetype(str(file), pt, index=2, layout_engine=ImageFont.Layout.BASIC)
        self.step = lru_cache(maxsize=32768)(self.advance)

    def advance(self, c):
        if c == "\n":
            return 0
        if c != " " and (
            ord(c) not in self.support
            or unicodedata.category(c) in {"Cc", "Co", "Cf", "Cs", "Mn", "Me"}
            or not self.font.getmask(c).getbbox()
        ):
            return None
        return self.font.getlength(c)

    def print(self, text, seed):
        rng = Random(seed)
        widths = list(map(self.step, text))
        if None in widths:
            return None
        w = rng.randrange(690, 1140)
        layout = list(wrap(text, widths, w, True))
        advance = rng.randrange(self.pt + 10, self.pt + 19)
        extra = rng.choice([0, self.pt // 3, self.pt // 2])
        total = 48 + len(layout) * advance + text.count("\n") * extra
        if len(layout) < 2 or total > 2048:
            return None
        im = Image.new("L", (w + 48, total), 255)
        pen = ImageDraw.Draw(im)
        refs = []
        y = 24 + self.pt
        for raw, sep, _ in layout:
            pen.text((24, y), raw, fill=0, font=self.font, anchor="ls")
            refs.append((len(raw), sep))
            y += advance + (extra if sep == "\n" else 0)
        assert "".join(raw + sep for raw, sep, _ in layout) == text
        return np.array(im), refs


def verified(pin, *, only=None):
    if not pin or sha(RECEIPT) != pin:
        raise ValueError("Supply the material receipt")
    report = read(RECEIPT)
    assert report["bindings"] == bindings()
    for filename in only or report["files"]:
        assert sha(SOURCE / filename) == report["files"][filename]
    return report
