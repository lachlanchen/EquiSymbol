"""Recover the first English and Chinese teaching pairs directly from their recorded pixels."""

from io import BytesIO
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from radial.stream_folio import png
from . import companions as data, frames, study as s
from .study import c
from equisymbol.visual_dialogue import ink, spot_ink


def measures(a, b):
    """Independent integer moments, in pixel-centre rather than corner coordinates."""
    if a.size != b.size:
        raise ValueError("A different frame")
    w, h = a.size
    total = xx = yy = 0
    counts = []
    weights = []
    for i, (p, q) in enumerate(
        zip(a.convert("L").tobytes(), b.convert("L").tobytes(), strict=True)
    ):
        mass = (p - q) ** 2
        weights.append(mass)
        if mass:
            y, x = divmod(i, w)
            total += mass
            xx += mass * (2 * x + 1)
            yy += mass * (2 * y + 1)
            counts.append((x, y))
    if not total:
        raise ValueError("No changed marks")
    X, Y = zip(*counts)
    rect = [min(X), min(Y), max(X) + 1, max(Y) + 1]
    return [total, xx, yy], rect, np.asarray(weights, dtype=np.uint16).reshape(h, w)


def trace(rec):
    if rec["frame"] not in set(t for group in frames.pools(rec["lang"]) for t in group):
        raise ValueError("Unknown teaching question")
    if rec["frame"].count("@") != 1 or len(set(rec["subjects"])) != 2:
        raise ValueError("One changed character required")
    questions = [rec["frame"].replace("@", h) for h in rec["subjects"]]
    pics = [
        ink.snapshot(q, serif=rec["serif"], damage=rec["damage"]) for q in questions
    ]
    if [ink.visual_hash(p) for p in pics] != rec["rgb"] or list(pics[0].size) != rec[
        "size"
    ]:
        raise ValueError("Changed original impression")
    stats, box, weights = measures(*pics)
    if stats != rec["moments"]:
        raise ValueError("Different signal")
    centre = [n / (2 * stats[0]) for n in stats[1:]]
    assert centre == list(data.centre(stats))
    # Preserve every original squared grey difference in an unsigned 16-bit PNG.
    saved = png(Image.fromarray(weights))
    with Image.open(BytesIO(saved)) as raster:
        assert np.array_equal(np.asarray(raster), weights)
    report = dict(
        input=rec,
        questions=questions,
        box=box,
        changed=int(np.count_nonzero(weights)),
        centre=centre,
    )
    return report, pics, saved


def examples(folder, rows, fields):
    out = []
    for i, lang in enumerate(("en", "zh")):
        rec = rows[i]
        assert rec["index"] == i and rec["lang"] == lang
        card, pics, saved = trace(rec)
        files = {}
        for j, im in enumerate(pics):
            z = 2 * i + j
            begin, end = fields["offsets"][z : z + 2]
            assert np.array_equal(spot_ink.sample(im).ravel(), fields["raw"][begin:end])
            assert np.array_equal(
                np.array(card["centre"], np.float32), fields["centres"][z]
            )
            files[f"{lang}-{j}.png"] = png(im)
        files[lang + "-response.png"] = saved
        card["files"] = {
            k: c.install(folder / k, lambda f: f.write(b)) for k, b in files.items()
        }
        out.append(card)
    return out


def main(pin):
    start = s.begin("teaching")
    fit, bindings = s.load("fit", pin)
    book, source = s.load("companions", fit["companion"])
    assert book["pairs"] == s.N and book["varied_excluded"] == 0
    bindings.update(source)
    bindings.update(
        c.pins(
            [
                Path(__file__).relative_to(Path.cwd()),
                s.R / "frames.py",
                "radial/stream_folio.py",
            ]
        )
    )
    ledger = c.consume(data.FOLDER / data.LABELS, book["files"][data.LABELS])
    try:
        rows = list(islice(ledger, 2))
    finally:
        ledger.close()
    dest = s.A / "teaching"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=s.A) as tmp:
        folder = Path(tmp)
        with np.load(
            c.check(data.FOLDER / data.NAME, book["files"][data.NAME]),
            allow_pickle=False,
        ) as archive:
            fields = {k: archive[k] for k in ("offsets", "centres", "raw")}
            details = examples(folder, rows, fields)
        folder.rename(dest)
    s.publish(
        "teaching",
        start,
        bindings,
        fit=pin,
        examples=details,
        response="uint16 squared luminance difference, same geometry as the two requests",
        selection="First pair in each language in the training file",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
