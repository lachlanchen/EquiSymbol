"""Prepare the small serving index alongside the three already verified weights.

The index is local. No screenshot, text of a question, weak OCR, teacher,
language model vocabulary or training example enters the deployment package.
"""

import json
import sys
from time import perf_counter

from equisymbol.document_eye import runtime as w, pages
from . import pathways as p, study as z, atlas as a
from .study import c


def contract():
    return [
        z.S / "pages.py",
        z.S / "runtime.py",
        z.S / "answer.py",
        z.S / "reader.py",
        z.A / "application.md",
        z.R / "package.py",
        pages.FONT,
        z.s.S / "eye.py",
        z.s.S / "context.py",
        "equisymbol/visible_reply.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_folio.py",
        "radial/stream_tape.py",
        "radial/stream_exchange.py",
        "radial/ilm/tokens.py",
    ]


def main(predict_pin):
    tick, bound = p.start("package", *contract(), z.path("predict"), *p.training())
    predict = z.read("predict", predict_pin)
    assert predict["verified"]
    fit = z.read("streams", predict["streams"])
    calibration = z.read("calibration", fit["calibration"])
    table, labels = a.names()
    glyphs = p.shapes()
    files = {}
    for name in w.FILES[:3]:
        key = name.split(".")[0]
        state = predict if key == "predict" else z.read(key, calibration[key])
        files[name] = state["state"]
        c.check(z.W / name, files[name])
    data = b"".join(
        tile + index.to_bytes(2, "little") for tile, index in sorted(glyphs.items())
    )
    meta = {
        "format": w.SPEC,
        "files": files,
        "font": c.digest(pages.FONT.read_bytes()),
        "labels": labels,
        "centre_threshold": calibration["calibrated"]["threshold"],
        "temperature": calibration["detected"]["temperature"],
    }
    # Confirm every printed column against the original painter.
    seen = 0
    for ch in table:
        try:
            raw = p.origin.bitmap(ch)
        except ValueError:
            continue
        assert pages.bitmap(ch) == raw
        seen += 1
    assert pages.FONT == p.origin.FONT
    files["directions.bin"] = c.install(z.W / "directions.bin", lambda f: f.write(data))
    blob = (
        json.dumps(meta, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    pin = c.install(z.W / w.NAME, lambda f: f.write(blob))
    stamp = perf_counter()
    opened = w.Reader.load(z.W, pin=pin)
    elapsed = perf_counter() - stamp
    assert opened.shapes == glyphs and list(opened.labels) == labels
    sizes = {n: (z.W / n).stat().st_size for n in (*w.FILES, w.NAME)}
    z.publish(
        "package",
        tick,
        bound,
        predict=predict_pin,
        calibration=fit["calibration"],
        files={**files, w.NAME: pin},
        bytes=sizes,
        model_total=sum(sizes.values()),
        shapes=len(glyphs),
        symbols=seen,
        about=opened.about,
        restore_seconds=elapsed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
