"""Independent CPU readout and quadratic audit for the short-answer reader."""

from __future__ import annotations
from collections import Counter
from functools import lru_cache
from pathlib import Path
import math
import re
import unicodedata
from decimal import Decimal
import numpy as np
from PIL import Image, ImageFont
from safetensors.numpy import load_file
from radial.stream_folio import Folio, Glyph

FONT = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
FONT_SHA256 = "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77"
DIGITS = re.compile(r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
VALUE = re.compile(r"[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def normalized(s):
    return unicodedata.normalize("NFKC", s).replace("\N{MINUS SIGN}", "-")


def numeric(s):
    t = normalized(str(s)).strip()
    return Decimal(t.replace(",", "")) if len(t) < 96 and VALUE.fullmatch(t) else None


def spans(s):
    # The normalised and original strings can have different numbers of cells.
    offsets = {0: 0}
    words = []
    n = 0
    for i, a in enumerate(s, 1):
        b = normalized(a)
        n += len(b)
        words.append(b)
        offsets[n] = i
    return "".join(words), offsets


def rule(s):
    """One rule for either task. Neither question nor collection may be supplied."""
    j = len(s) - len(s.lstrip())
    if j == len(s):
        return None
    if s[j] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" and (
        j + 1 == len(s) or not s[j + 1].isalnum()
    ):
        return j, j + 1
    data, offsets = spans(s)
    final = None
    for m in VALUE.finditer(data):
        final = (
            (offsets[m.start()], offsets[m.end()])
            if m.start() in offsets and m.end() in offsets
            else None
        )
    return final


def acceptable(s, option, truth):
    if option:
        return {
            (i, i + len(truth))
            for i in range(len(s) - len(truth) + 1)
            if s.startswith(truth, i)
            and not s[max(0, i - 1) : i].isalnum()
            and not s[i + len(truth) : i + len(truth) + 1].isalnum()
        }
    ref = numeric(truth)
    assert ref is not None
    out = set()
    t, ends = spans(s)
    for found in VALUE.finditer(t):
        a, b = found.span()
        if a not in ends or b not in ends:
            continue
        if re.search(r"(?:\.|\d,)\Z", t[:a]) or re.match(r"[.,]\d", t[b:]):
            continue
        if t[max(0, a - 1) : a].isdigit() and t[a] not in "+-":
            continue
        if t[b : b + 1].isdigit():
            continue
        if numeric(found.group()) == ref and numeric(s[ends[a] : ends[b]]) == ref:
            out.add((ends[a], ends[b]))
    return out


def grades(s, option, truth, choices):
    clean = s.strip()
    if option:
        strict = complete = clean == truth
        loose = (
            clean.startswith(truth) and not clean[len(truth) : len(truth) + 1].isalnum()
        )
    else:
        val = numeric(truth)
        assert val is not None
        strict = bool(clean and numeric(clean.splitlines()[-1]) == val)
        complete = numeric(clean) == val
        last = DIGITS.findall(normalized(clean))
        loose = bool(last and numeric(last[-1]) == val)
    present = acceptable(s, option, truth)

    def ok(x):
        if x is None:
            return False
        a, b = x
        inside = s[a:b]
        a += len(inside) - len(inside.lstrip())
        b -= len(inside) - len(inside.rstrip())
        return (a, b) in present

    return dict(
        strict=strict,
        identity=complete,
        relaxed=loose,
        occurs=bool(present),
        **{k: ok(x) for k, x in choices.items()},
    )


class Typeface:
    def __init__(self, font=FONT):
        from fontTools.ttLib import TTFont

        self.font = ImageFont.truetype(str(font), 24, index=2)
        with TTFont(font, fontNumber=2) as face:
            self.cmap = set(face.getBestCmap())
        self.missing = Counter()
        self.empty = Counter()

    @lru_cache(maxsize=2048)
    def cell(self, ch):
        r = Image.new("L", (32, 32), 255)
        if ch.isspace():
            return Glyph.from_image(r), "blank"
        if ord(ch) not in self.cmap:
            return Glyph.from_image(r), "missing"
        mask = self.font.getmask(ch, mode="L")
        im = Image.frombytes("L", mask.size, bytes(mask))
        box = im.getbbox()
        if not box:
            return Glyph.from_image(r), "empty"
        f = im.crop(box)
        f.thumbnail((32, 32), Image.Resampling.LANCZOS)
        r.paste(
            0,
            (
                (32 - f.width) // 2,
                (32 - f.height) // 2,
                (32 - f.width) // 2 + f.width,
                (32 - f.height) // 2 + f.height,
            ),
            f,
        )
        return Glyph.from_image(r), "ink"

    def paint(self, s):
        marks = []
        for ch in s:
            mark, status = self.cell(ch)
            if status == "missing":
                self.missing.update([ch])
            if status == "empty":
                self.empty.update([ch])
            marks.append(mark)
        return Folio(tuple(marks))


@lru_cache(maxsize=4096)
def pixel(width, height, rgba):
    im = Image.frombytes("RGBA", (width, height), rgba)
    page = Image.new("RGB", im.size, "white")
    page.paste(im, mask=im.getchannel("A"))
    u = max(1, round(width * (12 / max(width, height))))
    v = max(1, round(height * (12 / max(width, height))))
    x = Image.new("RGB", (12, 12), "white")
    x.paste(
        page.resize((u, v), Image.Resampling.LANCZOS), ((12 - u) // 2, (12 - v) // 2)
    )
    return 1.0 - np.asarray(x.convert("L")).ravel().astype(float) / 255.0


def features(ink, position):
    n = len(ink)
    x = np.zeros((n, 151), float)
    for i, tile in enumerate(ink.cells):
        k = n - 1 - i
        if not position:
            x[i, :144] = pixel(tile.width, tile.height, tile.rgba)
        x[i, 144:] = (
            i / max(n - 1, 1),
            i == 0,
            k == 0,
            1 / (i + 1),
            1 / (k + 1),
            math.log(n - i) / 6,
            math.log(n) / 6,
        )
    return x


class Weights:
    def __init__(self, path, position=False):
        self.p = {k: v.astype(float) for k, v in load_file(path).items()}
        self.position = position

    def norm(self, x, prefix):
        v = x - x.mean(1, keepdims=True)
        v /= np.sqrt((v * v).mean(1, keepdims=True) + 1e-5)
        return self.p[prefix + ".weight"] * v + self.p[prefix + ".bias"]

    def __call__(self, ink):
        p = self.p
        x = features(ink, self.position)
        z = self.norm(x @ p["eye.0.weight"].T + p["eye.0.bias"], "eye.1")
        z = z / (1 + np.exp(-z))
        for j, d in enumerate((1, 2, 4, 8)):
            a = f"blocks.{j}"
            w = p[a + ".conv.weight"]
            pads = np.pad(z, ((2 * d, 2 * d), (0, 0)))
            y = p[a + ".conv.bias"] + sum(
                pads[i * d : i * d + len(z)] @ w[:, :, i].T for i in range(5)
            )
            z = self.norm(z + y / (1 + np.exp(-y)), a + ".norm")
        return z @ p["read.weight"].T + p["read.bias"]


def exhaustive(logits):
    """Right is the outer loop, then left, to exhaust ties in native order."""
    if len(logits) == 0:
        return None, None
    if len(logits) > 1536:
        raise ValueError("Check the registered reply length")
    right, left = np.tril_indices(len(logits))
    logs = logits[left, 0].astype(float) + logits[right, 1].astype(float)
    i = int(logs.argmax())
    return (int(left[i]), int(right[i] + 1)), float(1 / np.exp(logs - logs[i]).sum())
