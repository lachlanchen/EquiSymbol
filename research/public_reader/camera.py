"""Exercise only the published camera, inside the directory created by assemble."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from threading import RLock

import cv2
import numpy as np
from PIL import Image
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import ink, print_page, reading
from radial.stream_folio import png


def variants(original):
    yield "source", original
    for turn in (90, 180, 270):
        yield str(turn), original.rotate(turn, expand=True)
    yield (
        "skew",
        original.rotate(
            -3.5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white"
        ),
    )


def measure(reader, picture):
    start = perf_counter()
    data = png(picture)
    item = reader.ingest(data)
    evidence = reader.camera.observe(item)
    done = perf_counter()
    canvas = reading.restore(item.assets()).picture()
    assert canvas.mode == picture.mode == "RGB"
    assert canvas.tobytes() == picture.tobytes() and canvas.size == picture.size
    mask = np.zeros((canvas.height, canvas.width), bool)
    for box, glyph in zip(item.positions, item.glyphs.cells, strict=True):
        assert glyph == glyph.anonymous()
        assert glyph.rgba == picture.crop(box.box).convert("RGBA").tobytes()
        x, y, a, b = box.box
        mask[y:b, x:a] = True
    count = int(mask.sum())
    if evidence.inspection:
        evidence.inspection.capture.verify()
    crops = evidence.cuts
    if crops:
        assert reading.restore(crops.assets()).glyphs == crops.glyphs
    return dict(
        rgb=ink.visual_hash(picture),
        restored=ink.visual_hash(canvas),
        original_rectangles=len(item.positions),
        covered_pixels=count,
        pixels=mask.size,
        one_region=len(item.positions) == 1 and count == mask.size,
        corrected=len(crops.glyphs) if crops else 0,
        proposed=len(evidence.marks.glyphs) if evidence.marks else 0,
        fallback=evidence.reason,
        orientation=evidence.inspection.capture.view.orientation.turns
        if evidence.inspection
        else None,
        seconds=done - start,
    )


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = perf_counter()
    reader = api.Reader(
        SimpleNamespace(lock=RLock(), detector=None), camera=print_page.Camera()
    )
    assert reader.ingest("Show me the word.").spelling() == "Show me the word."
    assert reader.camera.eye is None
    cases = {}
    for source in sorted(Path("equisymbol/sight_ui/examples").glob("*")):
        original = ink.photo(source.read_bytes())
        cases[source.name] = dict(
            file=sha256(source.read_bytes()).hexdigest(),
            views={tag: measure(reader, pic) for tag, pic in variants(original)},
        )
    assert len(cases) == 16
    groups = {}
    for tag in next(iter(cases.values()))["views"]:
        v = [item["views"][tag] for item in cases.values()]
        groups[tag] = dict(
            originals=len(v),
            pixel_exact=sum(r["rgb"] == r["restored"] for r in v),
            cuts=sum(bool(r["corrected"]) for r in v),
            proposed=sum(bool(r["proposed"]) for r in v),
            whole_image_fallback=sum(r["one_region"] for r in v),
            rectangles=sum(r["original_rectangles"] for r in v),
            median_s=float(np.median([r["seconds"] for r in v])),
        )
    for key, m in tuple(sys.modules.items()):
        if key.split(".")[0] in ("equisymbol", "research", "radial") and getattr(
            m, "__file__", None
        ):
            assert Path(m.__file__).resolve().is_relative_to(Path.cwd())
    print(json.dumps(dict(cases=cases, groups=groups, seconds=perf_counter() - start)))


if __name__ == "__main__":
    main()
