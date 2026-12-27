"""TRAIN-only mapping to the inherited physical direction bank."""

import unicodedata
import numpy as np
from research.ink_span import alphabet
from research.reading_coordinate import study as rc
from research.reading_coordinate.study import g
from . import study as z
from .study import c, s

PLAN = "f5f7edb2dfa5ff09bdff15fea309a21c1c86aa21b3ee668e8b01b5bfd2957cf4"
BANK = "1db6eaec6f73337740c89b4105680a1f365dfa2dc6ac237bc65c6ca3cbafe6f5"
SIZE = 7900
HEIGHT = 192
WIDTH = 256
SLOTS = 128
MAX_PATCHES = 65536
CALIBRATION = 64
PATCHES = "optical.u8"
LABELS = "optical.f32"
BODIES = "addresses.f32"
QUESTIONS = "issues.i32"
PAGES = "batches.gz"
EXAMPLES = "optical.zip"


def start(key, *extra, gpu=False):
    c.check(z.A / "retina.md", PLAN)
    return z.begin(
        key,
        z.A / "retina.md",
        z.R / "atlas.py",
        z.R / "raw.py",
        z.S / "__init__.py",
        s.file("alphabet"),
        s.R / "alphabet.py",
        s.S / "eye.py",
        g.R / "study.py",
        rc.R / "study.py",
        *extra,
        gpu=gpu,
    )


def load():
    return s.load("alphabet", BANK)


def names():
    meta = load()
    vocab = alphabet.vocab()
    table = {}
    labels = []
    for i, ids in enumerate(alphabet.columns(meta)):
        label = [vocab[idx] for idx in ids]
        assert all(len(ch) == 1 and ch not in table for ch in label)
        table.update({ch: i for ch in label})
        labels.append(label[0])
    assert len(labels) == meta["n"] == SIZE
    return table, labels


def optical():
    return c.check(g.EYE, g.read("fit", rc.GLASS)["state"])


def code(table, ch):
    key = table.get(ch)
    if key is None:
        text = unicodedata.normalize("NFKC", ch).lower()
        if len(text) == 1:
            return table.get(text, -1)
        return -1
    return key


def letters(piece):
    return "".join(v for v in piece.lstrip("▁") if not v.isspace())


def widths(piece):
    if len(piece) == 1:
        return [1]
    return [2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in piece]


def sites(table, row):
    """Continuous pixel coordinates. One record per visible scalar.
    Out-of-image or missing shapes retain an address in the reading course.
    """
    values = []
    for piece, box, label in zip(
        row["document"], row["document_bbox"], row["labels"], strict=True
    ):
        word = letters(piece)
        if not word:
            continue
        x0, x1, y0, y1 = box
        sizes = widths(word)
        step = (x1 - x0) / sum(sizes)
        y = (y0 + y1) * 0.5
        for ch, span in zip(word, sizes):
            width = step * span
            values.append(
                (
                    x0 + 0.5 * width,
                    y,
                    width,
                    y1 - y0,
                    code(table, ch),
                    float(label != "O"),
                )
            )
            x0 += width
    array = np.asarray(values, np.float32).reshape(-1, 6)
    if not np.isfinite(array).all():
        raise ArithmeticError("Unusable annotation")
    return array


def valid(boxes, w, h):
    x, y, a, b = boxes[:, :4].T
    return (
        (x >= 0)
        & (y >= 0)
        & (x < w)
        & (y < h)
        & (a >= 2)
        & (b >= 4)
        & (a <= 140)
        & (b <= 140)
    )


def sample_list(rows):
    """Identical photographs supply optical pixels once. Use no labels."""
    first = {}
    for r in rows:
        if r["allowed"]:
            first.setdefault(r["sha"], r)
    rank = sorted(first, key=lambda h: c.digest("retina-calibration-v1/" + h))
    assert len(rank) > CALIBRATION
    keep = rank[CALIBRATION:]
    whole, extra = divmod(MAX_PATCHES, len(keep))
    return [first[h] for h in rank[:CALIBRATION]], {
        h: whole + int(i < extra) for i, h in enumerate(keep)
    }


def as_map(record, name, dtype, shape):
    return np.memmap(z.file(record, name), mode="c", dtype=dtype).reshape(shape)
