"""Rebuild the matched line inventory from original QASPER TRAIN fields only."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from equisymbol import line_alphabet as a
from research.scientific_reading import study as raw
from . import study as s
from .study import c

RULE = "748e6266cb1685b630b452641e882a1dc53ca70ec2944a9b4c526489fa0a35ef"
TRAIN = "debf72a35a20031037ec43c0d1b5a198db01b142d4059b66b3c69dc5d3bf8d4f"
ROOT = Path("/usr/share/fonts")
TEX = Path("/usr/share/texmf/fonts/opentype/public")
DRAW = 98304
LENGTH = 72
LOG = "samples.jsonl.gz"
INK = "image.u8"
CODES = "labels.u8"
SEED = 30270115


def faces():
    specs = []
    for path, weight in (
        ("opentype/urw-base35/NimbusRoman", 8),
        ("truetype/liberation/LiberationSerif", 7),
        ("truetype/liberation/LiberationSans", 2),
        ("truetype/liberation/LiberationMono", 1),
        ("tex-gyre/texgyretermes", 7),
        ("lm/lmroman10", 10),
        ("tex-gyre/texgyreheros", 2),
        ("tex-gyre/texgyrepagella", 2),
    ):
        for style in ("Regular", "Bold", "Italic"):
            if path[:2] in ("tr", "op"):
                suf = ".ttf" if path.startswith("tr") else ".otf"
                font = ROOT / (path + "-" + style + suf)
            else:
                font = TEX / (path + "-" + style.lower() + ".otf")
            assert font.is_file(), font
            specs.append((font, weight * 8 if style == "Regular" else weight))
    return specs


def norm(text):
    x = unicodedata.normalize("NFKC", text).translate(
        str.maketrans(
            {
                "‐": "-",
                "‑": "-",
                "–": "-",
                "—": "-",
                "−": "-",
                "‘": "'",
                "’": "'",
                "“": '"',
                "”": '"',
                "…": "...",
                "\xad": "",
            }
        )
    )
    return "".join(ch for ch in " ".join(x.split()) if ch.isprintable())


def fields():
    documents = set()
    for row in c.consume(raw.W / "train.jsonl.gz", TRAIN):
        assert row["id"] not in documents
        documents.add(row["id"])
        for j, (key, pos, text) in enumerate(row["locations"]):
            phrase = norm(text)
            if len(phrase) >= 20:
                yield (row["id"], j, key, pos, phrase)
    assert len(documents) == 888


def phrase_pick(text, rng):
    n = len(text)
    length = int(rng.integers(5 if rng.random() < 0.12 else 27, LENGTH + 1))
    left = int(rng.integers(max(1, n - length + 1))) if rng.random() < 0.84 else 0
    end = min(n, left + length)
    if length > 15 and rng.random() < 0.74:
        if left and text[left - 1] != " ":
            next_word = text.find(" ", left, min(end, left + 10))
            if next_word >= 0:
                left = next_word + 1
        if end < n and text[end] != " ":
            current = text.rfind(" ", max(left + 5, end - 12), end)
            if current >= 0:
                end = current
    part = text[left:end].strip()
    if len(part) < 2:
        left = 0
        part = text[:length].strip()
    left = text.index(part, left)
    return left, part


@lru_cache(maxsize=768)
def font(path, pts):
    return ImageFont.truetype(str(path), pts, layout_engine=ImageFont.Layout.RAQM)


def strike(text, face):
    plane = Image.new("L", (len(text) * face.size * 2 + 32, face.size * 4))
    ImageDraw.Draw(plane).text((8, face.size), text, font=face, fill=255)
    box = plane.getbbox()
    if box is None or box[2] >= plane.width or box[3] >= plane.height:
        raise ValueError("Missing or truncated print")
    return np.asarray(plane.crop(box))


def render(text, path, pts, rng):
    raw = strike(text, font(path, pts))
    h = int(rng.integers(19, 29)) if rng.random() < 0.48 else 24
    img, w = a.fit_ink(raw, height=h, scale=float(rng.uniform(0.87, 1.16)))
    img = np.roll(img, int(rng.integers(-2, 3)), axis=0)
    which = rng.random()
    if which < 0.09:
        img = cv2.dilate(img, np.ones((1, 2), np.uint8))
    elif which < 0.11:
        img = cv2.erode(img, np.ones((1, 2), np.uint8))
    if rng.random() < 0.28:
        img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.4, 1.05)))
    if rng.random() < 0.30:
        img = cv2.convertScaleAbs(
            img, alpha=float(rng.uniform(0.68, 1.3)), beta=float(rng.uniform(0, 24))
        )
    if rng.random() < 0.28:
        ok, data = cv2.imencode(
            ".jpg", 255 - img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(32, 94))]
        )
        assert ok
        img = 255 - cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if not img.any():
        img, w = a.fit_ink(raw)
    frame = np.zeros((a.HEIGHT, a.WIDTH), np.uint8)
    frame[:, : img.shape[1]] = img
    return frame, w


FALLBACKS = (
    ROOT / "truetype/noto/NotoNaskhArabic-Regular.ttf",
    ROOT / "truetype/dejavu/DejaVuSans.ttf",
    ROOT / "opentype/noto/NotoSansCJK-Regular.ttc",
)


def inputs():
    return [
        *FALLBACKS,
        s.A / "blank.md",
        s.R / "strips.py",
        "equisymbol/line_alphabet.py",
        "equisymbol/visual_terms.py",
        raw.R / "study.py",
        c.check(raw.W / "train.jsonl.gz", TRAIN),
        c.check(s.A / "learning.md", RULE),
    ]


def main(pin):
    assert pin == RULE and __debug__
    cv2.setNumThreads(1)
    fa = faces()
    blank = []
    t, b = s.begin("strips", *inputs(), *(p for p, _ in fa))
    sources = list(fields())
    codes = a.codes()
    print(len(sources), a.alphabet_sha(), flush=True)
    dist = [k for k, (_, w) in enumerate(fa) for _ in range(w)]
    counts = Counter()
    y = np.zeros((DRAW, LENGTH + 1), np.uint8)
    seen = set()
    files = {}

    def fill(f):
        def generate():
            rng = np.random.default_rng(SEED)
            for i in range(DRAW):
                doc, j, field, pos, text = sources[rng.integers(len(sources))]
                seen.add(doc)
                font_key = dist[rng.integers(len(dist))]
                path = fa[font_key][0]
                size = int(rng.integers(14, 36))
                left, part = phrase_pick(text, rng)
                try:
                    picture, width = render(part, path, size, rng)
                except ValueError as err:
                    if str(err) != "Missing or truncated print":
                        raise
                    for fallback in FALLBACKS:
                        try:
                            picture, width = render(part, fallback, size, rng)
                            blank.append(dict(ordinal=i, font=fallback.name))
                            break
                        except ValueError as ex:
                            if str(ex) != "Missing or truncated print":
                                raise
                    else:
                        raise
                v = [codes.get(ch, a.UNREGISTERED) for ch in part]
                y[i, : len(v) + 1] = [len(v), *v]
                counts.update(v)
                raw = picture.tobytes()
                f.write(raw)
                if i % 8192 == 0:
                    print(i, sum(counts.values()), flush=True)
                yield dict(
                    source=doc,
                    location=j,
                    key=field,
                    offset=pos,
                    first=left,
                    marks=len(v),
                    label=c.digest(bytes(v)),
                    ink=c.digest(raw),
                    font=font_key,
                    size=size,
                    width=width,
                )

        files[LOG] = c.rows(s.W / LOG, generate())

    files[INK] = c.install(s.W / INK, fill)
    files[CODES] = c.install(s.W / CODES, lambda stream: stream.write(y.tobytes()))
    assert (s.W / INK).stat().st_size == DRAW * a.HEIGHT * a.WIDTH and (
        y[:, 0] > 0
    ).all()
    assert (
        max(counts) <= a.UNREGISTERED
        and min(counts) > 0
        and sum(counts.values()) == int(y[:, 0].sum())
    )
    s.finish(
        "strips",
        t,
        b,
        files=files,
        alphabet=a.alphabet_sha(),
        count=DRAW,
        available=len(sources),
        papers=len(seen),
        marks=sum(counts.values()),
        types=len(counts),
        unknown=counts[a.UNREGISTERED],
        font_changes=blank,
        earlier=dict(
            failed_stage="empty strip",
            wall_s_rounded=114,
            cpu_seconds=114.25298,
            peak_bytes=2029461504,
            swap_bytes=0,
        ),
        histogram={str(k): v for k, v in counts.items()},
        seed=SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
