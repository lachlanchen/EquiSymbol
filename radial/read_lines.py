"""Open a page as image cells and an independently inspectable language view."""

from __future__ import annotations
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import torch
from . import stream_flow as flow
from .stream_vision import StreamVision, image_from
from .stream_capture import cut
from .stream_exchange import dumps, loads
from .stream_ink_sheet import sheet, unpack
from .stream_page_reading import resolve, PIN
from .stream_selection_base import lexicon


HOME = Path(__file__).resolve().parents[1]
MODEL = HOME / "models/glyph-stream"


def h(value):
    return sha256(value).hexdigest()


@dataclass(frozen=True)
class Reader:
    camera: StreamVision
    joint: object
    layout: flow.Model

    @classmethod
    def load(cls):
        return cls(StreamVision.load(MODEL), lexicon(HOME)[1], flow.Model.load(PIN, MODEL / "flow"))

    @torch.inference_mode()
    def read(self, image, *, method="camera", confidence=0.0):
        raw = image_from(image)
        view = self.camera(raw)
        capture = cut(raw, view, self.joint.alphabet.spelling.tiles)
        capture.verify()
        message = resolve(self.layout, capture.folio, method, confidence=confidence)
        return capture, message

    def archive(self, capture, message):
        view = message.surface(self.joint)
        payload = {}
        for name, glyphs in (("original", capture.folio), ("reading", view)):
            stream = dumps(self.joint.encode(glyphs))
            restored = self.joint.read(loads(stream, self.joint)).cells
            if restored.strip_labels() != glyphs.strip_labels():
                raise ArithmeticError("Different pixels after reading the carrier")
            html = sheet(restored)
            if unpack(html).strip_labels() != glyphs.strip_labels():
                raise ArithmeticError("Different pixels after reading the image-only sheet")
            payload[name + ".eqg"] = stream
            payload[name + ".html"] = html
        result = message.record()
        result["language_view"] = view.fingerprint
        result["turns"] = int(capture.view.orientation.turns)
        result["deskew"] = float(capture.view.deskew)
        result["plane"] = list(capture.plane.size)
        result["rectangles"] = [
            dict(box=g.box, line=g.line, kind=g.method, proposed=g.suggested, confidence=g.confidence)
            for g in capture.folio.cells
        ]
        result["files"] = {name: h(blob) for name, blob in payload.items()}
        return payload, result


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--output", type=Path, required=True, help="New output folder")
    ap.add_argument(
        "--method",
        choices=flow.POLICIES,
        default="camera",
        help="How to interpret the camera's layout separators",
    )
    ap.add_argument(
        "--confidence", type=float, default=0.0, help="Leave lower-scoring signs in image form"
    )
    opt = ap.parse_args()
    if not 0 <= opt.confidence <= 1 or opt.output.exists():
        ap.error("Use a threshold from zero to one and a new directory")
    if opt.image.stat().st_size > 24 << 20:
        ap.error("Encoded image exceeds 24 MiB")
    t = perf_counter()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    service = Reader.load()
    img = opt.image.read_bytes()
    tr = perf_counter()
    scan, result = service.read(img, method=opt.method, confidence=opt.confidence)
    tb = perf_counter()
    archive, details = service.archive(scan, result)
    details.update(
        source=h(img),
        boundary_weights=PIN,
        confidence=opt.confidence,
        seconds=dict(load=tr - t, read=tb - tr, export=perf_counter() - tb),
    )
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=opt.output.parent) as folder:
        root = Path(folder)
        for name, data in archive.items():
            (root / name).write_bytes(data)
        (root / "reading.json").write_text(
            json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
        )
        root.rename(opt.output)
    print(details["text"])


if __name__ == "__main__":
    main()
