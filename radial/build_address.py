"""Pack the frozen Predict reader without a Python runtime or vocabulary head."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import argparse
import base64
import html
import io
import json
import re
import subprocess
from PIL import Image, ImageDraw, ImageFont

import numpy as np
from safetensors.numpy import load

from .build_pocket import HOME, ROOT, linker, replace1, vocabulary

MODELS = ROOT / "models/glyph-stream/address"
PIN = "0c29ff9480d28645dc0018c864e95b811a8664997f1950d2246d0ced994bff57"
FLOATS = 130530
CAPACITY = 16384
MEMORY = 32 * 2**20


def kernel():
    with TemporaryDirectory() as path:
        opts = "--target=wasm32 -msimd128 -mbulk-memory -O3 -ffreestanding -nostdlib -fno-exceptions -fno-rtti -ffp-contract=off -fno-math-errno -fno-trapping-math -std=c++17 -Wall -Werror".split()
        subprocess.run(
            ["clang++", *opts, "-c", str(HOME / "address.cpp"), "-o", "address.o"], cwd=path, check=True
        )
        subprocess.run(
            [
                *linker(),
                "address.o",
                "--no-entry",
                "--export-memory",
                "--allow-undefined",
                "--export=address",
                "--export=prepare",
                "--export=ask",
                "-z",
                "stack-size=131072",
                f"--initial-memory={MEMORY}",
                f"--max-memory={MEMORY}",
                "--strip-all",
                "-o",
                "kernel.wasm",
            ],
            cwd=path,
            check=True,
        )
        return (Path(path) / "kernel.wasm").read_bytes()


def compact(raw=None, pin=PIN):
    if raw is None:
        raw = (MODELS / "predict.safetensors").read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Incorrect visual model")
    model = load(raw)
    chunks = []

    def add(k, typ="linear"):
        t = model.pop(k + ".weight")
        if t.ndim == 3:
            t = t.transpose(2, 1, 0)
        elif t.ndim == 2:
            t = t.T
        chunks.append(t)
        if typ != "no-bias":
            chunks.append(model.pop(k + ".bias"))

    for j in (0, 1, 3, 4):
        add("visual.transform." + str(j))
    add("visual.identity", "no-bias")
    add("combine")
    for j in range(5):
        for part in ("norm", "mix", "project"):
            add(f"context.{j}.{part}")
    for part in ("readout", "code", "decline"):
        add(part)
    if model or any(v.dtype != np.float32 or not np.isfinite(v).all() for v in chunks):
        raise ValueError("Incompatible weights")
    values = np.concatenate([t.reshape(-1) for t in chunks])
    if len(values) != FLOATS:
        raise ValueError("Unexpected parameter count")
    return values.astype("<f4").tobytes()


# arXiv year, identified from v1. The prose below is a new reading guide.
# This inventory is used only when typesetting and citing the illustration.
ENTRIES = (
    (
        "attention",
        "1706.03762",
        "The Transformer lets every word draw information from distant words. Its layers combine many such views in parallel. Vaswani and colleagues.",
    ),
    (
        "context",
        "1810.04805",
        "BERT learns to replace words hidden in a passage. It reads text on either side of a gap before choosing a replacement. Devlin and colleagues.",
    ),
    (
        "distillation",
        "1503.02531",
        "A small network can learn from the relative probabilities that a larger one gives to the alternatives. Hinton, Vinyals and Dean.",
    ),
    (
        "language",
        "2512.10942",
        "VL-JEPA learns to predict representations of language from a visual input and a query. A decoder can turn the prediction into words when needed.",
    ),
    (
        "masking",
        "2111.06377",
        "A masked autoencoder reads a small fraction of the patches in a picture. Its decoder tries to reconstruct the pixels in the missing patches. He and colleagues.",
    ),
    (
        "pixels",
        "2207.06991",
        "PIXEL renders sentences into pictures. It learns from missing patches of the printed text, including patches that cut across a character. Rust and colleagues.",
    ),
    (
        "planning",
        "2506.09985",
        "V-JEPA 2 learns from large amounts of video. An extension trained with actions predicts what a robot might see after moving.",
    ),
    (
        "prediction",
        "2301.08243",
        "I-JEPA sees part of an image and predicts the features of several hidden regions. A second encoder supplies the learning targets. Assran and colleagues.",
    ),
    (
        "retrieval",
        "2005.11401",
        "A generator can consult an external collection of documents. A learned retriever finds passages that might help answer the question. Lewis and colleagues.",
    ),
    (
        "translation",
        "1609.08144",
        "The Google neural translation system divides words into smaller units. This helps it handle names and words that occur rarely. Wu and colleagues.",
    ),
    (
        "video",
        "2404.08471",
        "V-JEPA learns to predict the features of missing regions in space and time. A moving object offers clues about its later position. Bardes and colleagues.",
    ),
    (
        "vision",
        "2010.11929",
        "A Vision Transformer represents a picture as a sequence of patches. It learns relations between them before classifying the whole image. Dosovitskiy and colleagues.",
    ),
)


def specimen():
    """Produce just the photograph, visible labels and print-only reference boxes."""
    home = Path("/usr/share/fonts/truetype/liberation")

    def font(face, n):
        return ImageFont.truetype(str(home / ("LiberationSerif-" + face + ".ttf")), size=n)

    image = Image.new("L", (1600, 1830), 255)
    draw = ImageDraw.Draw(image)
    plain = font("Regular", 32)
    bold = font("Bold", 37)
    small = font("Italic", 26)
    draw.text((81, 47), "NOTES ON READING", font=small, fill=45, anchor="ls")
    draw.text((1519, 47), "Studies in machine learning     /     1", font=small, fill=45, anchor="rs")
    marks = []
    for i, (name, cite, definition) in enumerate(ENTRIES):
        x = 81 + (i // 6) * 747
        y = 135 + 275 * (i % 6)
        origin = x
        spans = []
        year = "[20" + cite[:2] + "]"
        for face, text in ((bold, name), (plain, year)):
            box = draw.textbbox((x, y), text, font=face, anchor="ls")
            spans.append(list(box))
            draw.text((x, y), text, font=face, anchor="ls", fill=0)
            x = box[2] + 14
        marks.append(dict(subject=name, year=year, boxes=spans))
        text = ""
        for word in definition.split():
            more = (text + " " + word).lstrip()
            if x + plain.getlength(more) > origin + 688:
                draw.text((x, y), text, font=plain, anchor="ls", fill=0)
                x = origin
                y += 40
                text = word
            else:
                text = more
        draw.text((x, y), text, font=plain, anchor="ls", fill=0)
        if y > 135 + 275 * (i % 6) + 200:
            raise ValueError("long column")
    draw.text(
        (81, 1790),
        "Dates refer to the first arXiv version. The headings are subject labels.",
        font=small,
        anchor="ls",
        fill=45,
    )
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue(), marks


def atlas():
    from .ilm.language import Input
    from .stream_folio import Folio

    text = "".join(map(chr, range(32, 127)))
    known = Input("trained").stream(text).visual
    if len(known) != 95:
        raise ValueError("press layout")
    # Opaque black ink, recorded at the full training resolution.
    assert all(c.width == 32 and c.height == 32 for c in known.cells)
    data = known.framed()
    assert Folio.read(data) == known
    return data


def bundle(*, original=False):
    from .ilm.spacing import source
    from .ilm.paper import assets, PROGRAM
    from .stream_ink_sheet import _HEAD

    js, scan, filter_weights = assets()

    def src(name):
        return (HOME / (name + ".js")).read_text()

    leaf, _ = specimen()
    data = dict(
        filter=scan,
        vision=filter_weights,
        kernel=kernel(),
        model=compact(),
        page=leaf,
        dictionary=vocabulary(),
        press=atlas(),
    )
    pack = {k: base64.b64encode(v).decode("ascii") for k, v in data.items()}
    js = "\n".join(
        [
            '"use strict";',
            "const BookCarrierHead=" + json.dumps(_HEAD.decode()) + ";",
            src("core"),
            js.removesuffix(PROGRAM) if original else source(),
            *(
                src(n)
                for n in ("glyphs", "book_score", "book_sheet", "address", "address_api", "address_ui")
            ),
        ]
    )
    if not original:
        js = replace1(js, "grid = PocketColumn.bands(s);", 'grid = PocketColumn.bands(s,"auto",{});')
    if re.search(r"</script", js, re.I):
        raise ValueError("unsafe script")
    links = " ".join(
        f'<a target="_blank" rel="noreferrer" href="https://arxiv.org/abs/{item}">{html.escape(key)}</a>'
        for key, item, _ in ENTRIES
    )
    page = (HOME / "address.html").read_text()
    for name, content in (
        ("STYLE", (HOME / "address.css").read_text()),
        ("PAPERS", links),
        ("ASSETS", json.dumps(pack, separators=(",", ":"))),
        ("PROGRAM", js),
    ):
        page = replace1(page, "<!--" + name + "-->", content)
    return page.encode(), {k: dict(bytes=len(v), sha256=sha256(v).hexdigest()) for k, v in data.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "docs/address.html")
    p.add_argument(
        "--original",
        action="store_true",
        help="Use the archived page filter without a local pitch estimate",
    )
    opts = p.parse_args()
    out = opts.output
    doc, assets = bundle(original=opts.original)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(doc)
    print(json.dumps(dict(bytes=len(doc), sha256=sha256(doc).hexdigest(), assets=assets)))


if __name__ == "__main__":
    main()
