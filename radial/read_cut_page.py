"""Read the visible positions on a printed page with the compact glyph model.

A page scan can yield an editable, lossless image stream even when no proposed
spelling is trusted. The physical view, character estimates and accepted
letters remain distinct. No text handoff or external service is needed.
"""

from __future__ import annotations

from argparse import ArgumentParser
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import cv2
import torch

from .stream_cut_reader import restore, from_estimates, PIN, ASSETS
from .stream_intermediate import save_observations
from .read_lines import Reader, h, PIN as LAYOUT, materials


@torch.inference_mode()
def capture(service, reader, image, threshold):
    shot, _ = service.read(image, method="camera")
    page = shot.folio
    (values,) = reader.observe([page])
    (est,) = reader.project([page], [values])
    message = from_estimates(service.layout, page, est, threshold)
    return shot, message, values, est


def archive(service, shot, message, values, est):
    files, detail = service.archive(shot, message)
    data = save_observations(est.original, est.alphabet, values)
    files["observation.eqr"] = data
    detail["files"]["observation.eqr"] = h(data)
    detail.update(
        fit=PIN,
        model=ASSETS,
        layout=LAYOUT,
        alphabet=est.alphabet,
        hypotheses=est.letters,
        probability=est.probability,
        rival=est.rival,
        equisymbol=b64encode(est.data).decode("ascii"),
    )
    return files, detail


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--confidence", type=float, default=0.95, help="Preserve lower scoring cells as images"
    )
    a = p.parse_args()
    if not 0 <= a.confidence <= 1 or a.output.exists():
        p.error("Use a confidence from zero to one and a new directory")
    if a.image.stat().st_size > 24 << 20:
        p.error("Encoded image exceeds 24 MiB")
    start = perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    scan = Reader.load()
    reader = restore()
    raw = a.image.read_bytes()
    loaded = perf_counter()
    shot, message, values, est = capture(scan, reader, raw, a.confidence)
    read = perf_counter()
    payload, detail = archive(scan, shot, message, values, est)
    detail.update(
        source=h(raw),
        camera="print",
        camera_materials=materials("print"),
        confidence=a.confidence,
        seconds=dict(load=loaded - start, read=read - loaded, export=perf_counter() - read),
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as temp:
        dest = Path(temp)
        for name, blob in payload.items():
            (dest / name).write_bytes(blob)
        (dest / "reading.json").write_text(
            json.dumps(detail, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        dest.rename(a.output)
    print(detail["text"])


if __name__ == "__main__":
    main()
