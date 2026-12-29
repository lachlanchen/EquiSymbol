"""Whole-page question answering with addressable original marks.

No file in the training archive is needed at serve time. Load once and call
reader.page(...) to reuse the same visual observation across questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from struct import pack
from threading import RLock
from time import perf_counter
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors.torch import load_file
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from equisymbol.ink_span import context
from . import answer, observe, reader, retina
from .pages import FONT, Page, matte, open_page, sha

HOME = Path(__file__).resolve().parents[2] / ".local/stream-v1/document-eye"
NAME = "page-reader-v1.json"
SPEC = "EquiSymbol/DocumentEye/1"
FILES = (
    "centres.safetensors",
    "fovea.safetensors",
    "predict.safetensors",
    "directions.bin",
)


def checked(path, pin):
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != pin:
        raise ValueError(f"Unexpected file digest for {path.name}")
    return path


def load_spec(folder, pin):
    raw = (folder / NAME).read_bytes()
    if pin and pin != sha(raw):
        raise ValueError("Wrong release manifest")
    item = json.loads(raw)
    if item["format"] != SPEC or set(item["files"]) != set(FILES):
        raise ValueError("Unrecognized reading bundle")
    if len(item["labels"]) != 7900 or any(
        not isinstance(c, str) or len(c) != 1 for c in item["labels"]
    ):
        raise ValueError("Invalid label index")
    threshold, temp = item["centre_threshold"], item["temperature"]
    if not (0 < threshold < 1 and 0 < temp < 1e5):
        raise ValueError("Invalid calibration settings")
    checked(FONT, item["font"])
    for key in FILES:
        checked(folder / key, item["files"][key])
    mapping = (folder / "directions.bin").read_bytes()
    if len(mapping) < 130 or len(mapping) % 130:
        raise ValueError("Damaged direction index")
    shapes = {}
    for i in range(0, len(mapping), 130):
        tile, index = (
            mapping[i : i + 128],
            int.from_bytes(mapping[i + 128 : i + 130], "little"),
        )
        if not any(tile) or tile in shapes or index >= 7900:
            raise ValueError("Invalid direction")
        shapes[tile] = index
    return item, shapes, sha(raw)


def network(folder, item, device):
    def restore(name, constructor):
        state = load_file(folder / (name + ".safetensors"))
        with torch.device("meta"):
            net = constructor(state)
        net.load_state_dict(state, strict=True, assign=True)
        return net.eval().requires_grad_(False).to(device)

    centres = restore("centres", lambda _: retina.Centres()).to(
        memory_format=torch.channels_last
    )
    fovea = restore(
        "fovea",
        lambda data: retina.Fovea(torch.empty_like(data["bank"], device="meta")),
    )
    fovea.trunk.to(memory_format=torch.channels_last)
    camera = observe.Camera(
        centres, fovea, item["centre_threshold"], item["temperature"]
    )
    model = restore("predict", lambda _: reader.PageReader(context.Reader(7900, 11)))
    return camera, model


class Envelope(NamedTuple):
    record: dict
    files: dict[str, bytes]

    def save(self, path):
        path = Path(path)
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, blob in self.files.items():
            with (path / name).open("xb") as out:
                out.write(blob)
        with (path / "reading.json").open("x", encoding="utf-8") as out:
            json.dump(self.record, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")


def overview(pic, frames=(), width=1760, height=4000):
    ratio = min(width / pic.width, height / pic.height, 1.0)
    size = tuple(max(1, round(d * ratio)) for d in pic.size)
    out = pic.resize(size, Image.Resampling.LANCZOS) if size != pic.size else pic.copy()
    if len(frames):
        pen = ImageDraw.Draw(out, "RGBA")
        sx, sy = out.width / pic.width, out.height / pic.height
        for x, y, a, b in frames:
            lo, top = int(sx * x), int(sy * y)
            right, bottom = (
                max(lo, int(np.ceil(sx * a)) - 1),
                max(top, int(np.ceil(sy * b)) - 1),
            )
            pen.rectangle((lo, top, right, bottom), fill=(250, 193, 44, 80))
            pen.line((lo, bottom, right, bottom), fill=(198, 46, 8, 255), width=2)
    return out


def verify(encoded, page, positions, expected):
    """Both representations must independently reproduce every original cell."""
    if Carrier.receive(lexicon(), encoded).ink != expected:
        raise ArithmeticError("The answer tape does not match the source")
    with Image.open(BytesIO(page)) as im:
        if print_run.recover(im, positions) != expected:
            raise ArithmeticError("The answer plate does not match the source")


def describe(page):
    return dict(
        channel=page.origin,
        dimensions=list(page.picture.size),
        rgb=page.key,
        sites=len(page.view.marks),
        proposed=page.view.before_limit,
        clipped=page.clipped,
        rectangles=page.boxes.tolist(),
    )


@dataclass(frozen=True)
class Reply:
    source: Page
    question: Page
    posterior: np.ndarray
    sites: tuple[int, ...]
    stop: str
    text: str
    estimate_seconds: float

    @property
    def glyphs(self):
        return self.source.take(self.sites)

    @property
    def boxes(self):
        return self.source.boxes[list(self.sites)].tolist()

    @property
    def ink(self):
        result = sha256(pack("<I", len(self.sites)))
        for box in self.boxes:
            patch = self.source.picture.crop(tuple(box))
            result.update(pack("<II", *patch.size))
            result.update(patch.tobytes())
        return result.hexdigest()

    def export(self, *, full=True):
        at = perf_counter()
        self.source.validate()
        self.question.validate()
        files = {
            "selection.png": png(overview(self.source.picture, self.boxes)),
            "question.png": png(overview(self.question.picture)),
        }
        data = dict(
            model=self.source.stamp,
            source=describe(self.source),
            question=describe(self.question),
            stop=self.stop,
            complete=self.stop == "complete",
            sites=list(self.sites),
            boxes=self.boxes,
            ink=self.ink,
            readback=self.text,
            readback_kind="independent optical estimate",
            estimate_seconds=self.estimate_seconds,
        )
        if self.sites:
            glyphs = self.glyphs
            eqg = Carrier.make(lexicon(), glyphs).payload
            image, boxes = print_run.proof(glyphs)
            raw = png(image)
            verify(eqg, raw, boxes, glyphs)
            files.update({"answer.eqg": eqg, "answer.png": raw})
            data.update(
                answer_rectangles=[list(x) for x in boxes], surface=glyphs.fingerprint
            )
        if full:
            if len(self.source.boxes):
                files["source.eqg"] = self.source.transport()
            files["question.eqg"] = self.question.transport()
        data["sha256"] = {k: sha(b) for k, b in files.items()}
        data["export_seconds"] = perf_counter() - at
        return Envelope(data, files)


class Reader:
    """One visual reader with a reusable observation and no response cache."""

    def __init__(self, camera, model, shapes, labels, stamp):
        self.camera, self.model = camera, model
        self.shapes = shapes
        self.labels = tuple(labels)
        self.stamp = stamp
        self.lock = RLock()

    @classmethod
    def load(cls, folder=HOME, *, device="cpu", pin=None):
        folder = Path(folder)
        if not (folder / NAME).is_file():
            raise FileNotFoundError("This reader needs its local DocumentEye weights.")
        spec, shapes, stamp = load_spec(
            folder, pin or os.getenv("EQUISYMBOL_PAGE_SHA256")
        )
        camera, model = network(folder, spec, torch.device(device))
        return cls(camera, model, shapes, spec["labels"], stamp)

    @property
    def about(self):
        modules = [self.model, self.camera.centres, self.camera.fovea]
        return dict(
            release=self.stamp,
            device=str(self.camera.device),
            parameters=sum(p.numel() for m in modules for p in m.parameters()),
            buffers=sum(p.numel() for m in modules for p in m.buffers()),
        )

    def page(self, value):
        with self.lock:
            if isinstance(value, Page):
                if value.stamp != self.stamp:
                    raise ValueError("Observation belongs to another reader")
                value.validate()
                return value
            return open_page(self.camera, self.shapes, value, self.stamp)

    def question(self, value):
        with self.lock:
            return open_page(self.camera, self.shapes, value, self.stamp, question=True)

    @torch.inference_mode()
    def ask(self, question, *, page):
        tic = perf_counter()
        with self.lock:
            source, q = self.page(page), self.question(question)
            values = answer.readout(self.model, source.view.marks, q.view.marks)
            if not np.isfinite(values).all():
                raise ArithmeticError("Non-finite reading")
            sites = tuple(answer.select(values, False)["grid"].tolist())
            stop = (
                "complete"
                if sites
                else ("empty" if len(source.view.marks) else "no_marks")
            )
            cells = source.take(sites)
            # Only now attach a noisy keyboard spelling, using the returned marks.
            rows = self.camera.cells([matte(c.original()) for c in cells.cells])
            text = "".join(self.labels[int(j)] for j in rows[:, 0])
            return Reply(source, q, values, sites, stop, text, perf_counter() - tic)
