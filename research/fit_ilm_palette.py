"""Fit an int8 query transformation without any passages or answer supervision."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from radial.ilm import palette as eq
from radial.ilm.ink import measure
from radial.ilm.language import Input
from radial.stream_folio import Glyph
from research import emit_book_point as book
from research.ilm_book_inputs import FONTROOT
from research.emit_book_point import sha, read, check, write

HOME = book.HOME / "style"
CACHE = book.CACHE / "style"
PACKAGE = Path("models/glyph-stream/address/bridge")
MODEL = PACKAGE / "latin.eqp"
FULL = CACHE / "direct.f64"
FIT = HOME / "fit.json"
PLAN = HOME / "protocol.md"
SIZES = (16, 20, 24, 28, 32, 36, 40, 44)
FONTS = tuple(
    FONTROOT / ("truetype/" + family + "/" + base + "-" + style + ".ttf")
    for family, base in (
        ("liberation", "LiberationSerif"),
        ("liberation", "LiberationSans"),
        ("liberation", "LiberationMono"),
        ("noto", "NotoSerif"),
        ("noto", "NotoSans"),
    )
    for style in ("Regular", "Bold", "Italic", "BoldItalic")
)
EXTRA = {
    "italic": (FONTROOT / "truetype/lato/Lato-Italic.ttf", 31),
    "mono": (FONTROOT / "truetype/ubuntu/UbuntuMono-R.ttf", 23),
}
FACES = (*book.FACES, *EXTRA)


def fixture(receipt, protocol):
    check(sha(PLAN) == protocol and sha(book.PREPARE) == receipt, "study design")
    base = read(book.PREPARE)
    check(base["counts"]["fit"]["questions"] == 4188, "training questions")
    source = {"source": receipt, "protocol": protocol}
    source["files"] = {
        str(p): sha(p)
        for p in map(
            Path,
            (
                "radial/ilm/palette.py",
                "research/fit_ilm_palette.py",
                "radial/ilm/ink.py",
                "tests/test_ilm_palette.py",
            ),
        )
    }
    source["fonts"] = {str(p.relative_to(FONTROOT)): sha(p) for p in FONTS}
    check(len(set(source["fonts"].values())) == 20, "distinct training fonts")
    return source


@lru_cache(maxsize=180)
def font(path, size):
    return ImageFont.truetype(str(path), size=size)


@lru_cache(maxsize=16384)
def render(ch, path, size):
    a = Image.new("L", (72, 72), 255)
    draw = ImageDraw.Draw(a)
    style = font(path, size)
    x, y, r, d = draw.textbbox((36, 36), ch, font=style, anchor="mm")
    check(0 <= x < r <= 72 and 0 <= y < d <= 72, "clipping")
    draw.text((36, 36), ch, font=style, fill=0, anchor="mm")
    return Glyph.from_image(a)


def anchors(receipt):
    pages = book.roster(receipt, "fit")
    words = [w["head"] for p in pages for w in p["entries"]]
    check(len(words) == 4188 and len(pages) == 484, "training roster")
    symbols = sorted(set("".join(words)))
    check(all("a" <= c <= "z" for c in symbols), "scope")
    press = Input("trained")
    raw = [(c, press.stream(c).visual.cells[0]) for c in symbols]
    return sorted(raw, key=lambda t: bytes(measure(t[1])[: eq.MEASURED]))


def authenticated(pin):
    check(sha(FIT) == pin, "training seal")
    rec = read(FIT)
    a = rec["bindings"]
    check(a == fixture(a["source"], a["protocol"]), "training inputs")
    check(sha(FULL) == rec["full"], "unaltered full precision")
    code = eq.Palette.load(MODEL, rec["model"])
    raw = np.fromfile(FULL, dtype="<f8").reshape(eq.D, len(code.centers) - 1)
    return code, raw


def main(receipt, protocol):
    tick = book.begin()
    bindings = fixture(receipt, protocol)
    check(not any(p.exists() for p in (FULL, FIT, MODEL)), "existing fit")
    rows = anchors(receipt)
    views = [(g, tuple(render(c, path, n) for path in FONTS for n in SIZES)) for c, g in rows]
    packed, record = eq.Palette.train(views)
    # Independent saddle-point solve. Use both coefficient and prediction checks.
    reference = np.stack([measure(g) for g, _ in views])
    x = np.stack([measure(v) for _, obs in views for v in obs])
    k = len(reference)
    target = np.repeat(np.arange(k), len(FONTS) * len(SIZES))
    v = eq.simplex(k)
    t = eq.features(reference)
    z = eq.features(x)
    mat = np.block([[z.T @ z + np.eye(eq.D), t.T], [t, np.zeros((k, k))]])
    rhs = np.vstack([z.T @ v[target], v])
    independent = np.linalg.solve(mat, rhs)[: eq.D]
    w, _ = eq.solve(reference, x, target)
    gap = float(np.max(np.abs(independent - w)))
    check(
        gap < 1e-9 and np.array_equal(eq.project(reference, independent), np.arange(k)),
        "independent solution",
    )
    compressed = eq.Palette.unpack(packed.pack())
    for way in ("align", "nearest"):
        check(np.array_equal(compressed.transform(reference, way), reference), "ordinary preservation")
    full, rounded, near = eq.project(x, w), compressed.indices(x), compressed.indices(x, "nearest")
    check(np.array_equal(full, eq.project(x, independent)), "constraint replay")
    y = t @ compressed.matrix() @ v.T
    margin = np.diag(y) - np.max(np.where(np.eye(k, dtype=bool), -np.inf, y), axis=1)
    check(np.min(margin) > 0, "lost separation")
    identity = book.commit([g.digest for g, _ in views])
    impressions = book.commit([g.digest for _, q in views for g in q])
    PACKAGE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    MODEL.write_bytes(packed.pack())
    FULL.write_bytes(w.astype("<f8").tobytes())
    stats = dict(
        float=int((full == target).sum()),
        quantized=int((rounded == target).sum()),
        nearest=int((near == target).sum()),
        changes=int((rounded != full).sum()),
        anchors=k,
        min_margin=float(np.min(margin)),
        max_error=gap,
    )
    write(
        FIT,
        dict(
            bindings=bindings,
            sizes=list(SIZES),
            anchors=identity,
            views=impressions,
            model=sha(MODEL),
            full=sha(FULL),
            bytes=MODEL.stat().st_size,
            solution=record,
            check=stats,
            cost=book.cost(tick),
        ),
    )
    authenticated(sha(FIT))
    print(sha(FIT), sha(MODEL), stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
