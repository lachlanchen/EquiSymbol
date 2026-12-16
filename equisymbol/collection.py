"""Read many questions about the same heterogeneous collection of documents.

Opening materializes only the images and the detected layout. Search and
answer selection run afresh on every question. No answers, strings, or class
scores are cached. A working image and a source image are returned together.
"""

from __future__ import annotations

from copy import copy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from radial.stream_folio import png
from radial.stream_scalar import RADIX
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_unlabelled_reader import CAMERA_SHA
from .across_pages import AcrossPages
from .bundle_evidence import Bundle, Pictures
from .context_reader import Reader
from .continuation_camera import components
from .evidence_pair import Selector
from .visual_language import VisualLanguage

SCHEMA = "visual-collection/1"


def resolve(manifest, checksum):
    """Authenticate the release, including the reader-camera ancestry certificate."""
    src = Path(manifest)
    data = src.read_bytes()
    if not checksum or sha256(data).hexdigest() != checksum:
        raise ValueError("Unknown collection release")
    spec = json.loads(data)
    if spec.get("format") != SCHEMA or spec.get("eye") != CAMERA_SHA:
        raise ValueError("Unknown optical model")
    keys = set(spec["parts"])
    if not {"reader", "camera", "linked"} <= keys <= {"reader", "camera", "linked", "table"}:
        raise ValueError("Incomplete collection release")
    files = {}
    for name, record in spec["parts"].items():
        path = Path(record["file"])
        if path.name != str(path) or path.name in ("", "..") or not record["sha256"]:
            raise ValueError("Expected a local component")
        path = src.parent / path
        if path.stat().st_size != record["bytes"]:
            raise ValueError("Wrong component length")
        files[name] = (path, record["sha256"])
    return spec["backbone"], files


class CollectionReader(AcrossPages):
    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", selection="linked", batch=16):
        if selection not in ("linked", "all"):
            raise ValueError("Choose linked evidence or full context")
        backbone, files = resolve(manifest, checksum)
        path, digest = files["reader"]
        reader = Reader.load(path, arm="shared", checksum=digest, device=device)
        reader, camera = components(reader, backbone, files["camera"], table=files.get("table"))
        if camera.eye.context != reader.fit or camera.eye.learning != "joint":
            raise ValueError("Unexpected camera")
        index = None
        if selection == "linked":
            path, digest = files["linked"]
            index = Selector.load(path, checksum=digest, mode="linked", device=device)
        return cls(reader, camera, index, batch=batch)

    def open(self, articles):
        return Collection(self, articles)


class Collection:
    def __init__(self, reader, articles):
        """Accept two to sixteen raw page images or (title, body) pairs."""
        self.reader = reader
        self._book = reader.prepare(" ", articles)
        # Each question gets its own mutable address book. The page arrays
        # and the immutable glyphs in the original address book can be shared.
        for article in self._book.articles:
            article.title.flags.writeable = False
            article.body.flags.writeable = False

    def inventory(self):
        return [
            dict(heading=len(a.title), body=len(a.body), geometry=a.boxes is not None, issue=a.failure)
            for a in self._book.articles
        ]

    def request(self, question):
        """Insert a question at new local addresses without changing earlier requests."""
        book = copy(self._book.pictures)
        if not isinstance(book, Pictures):
            raise TypeError("Expected a collection of pictures")
        book.cells = book.cells.copy()
        book._ids = book._ids.copy()
        book.white = book.white.copy()
        q = book.encode(self.reader.layer.prepare(question).working.cells)
        if not len(q):
            raise ValueError("Empty visual question")
        return Bundle(book, q, self._book.articles)

    def ask(self, question, *, project=True):
        return self.reader.read(self.request(question), project=project)


@torch.inference_mode()
def represent(reader, answer, *, pictures_only=False):
    """Serialize two lossless anonymous streams, with optional original scalar evidence."""
    meta = dict(
        chosen=answer.chosen,
        issue=answer.issue,
        selection=asdict(answer.prediction) if answer.prediction else None,
        address=asdict(answer.location) if answer.location else None,
        boxes=answer.boxes,
    )
    if answer.issue:
        return meta, {}
    files = {}
    if len(answer.visual) != len(answer.evidence) or not len(answer.visual):
        raise ValueError("Expected two aligned visual streams")
    for name, stream in (("original", answer.evidence), ("visual", answer.visual)):
        payload = sheet(stream)
        if unpack(payload).fingerprint != stream.fingerprint:
            raise ValueError("Lost visual identity")
        files[name + ".html"] = payload
        files[name + ".png"] = png(stream.canvas(columns=min(len(stream), 48), side=48))
    if not pictures_only:
        law = VisualLanguage.posterior(reader, answer.visual)
        projected = law.map()
        if answer.spelling is not None and answer.spelling != projected.text:
            raise ValueError("Inconsistent reading")
        meta["spelling"] = dict(
            text=projected.text,
            digits=projected.digits,
            logp=projected.logp,
            format="three scalar digits in visual order",
        )
        # Preserve the complete implicit simplex distribution for downstream
        # comparison, including modes not captured by the scalar string.
        arr = law.logits.detach().cpu().numpy().astype("<f4")
        files["simplex.f32"] = arr.tobytes()
        meta["simplex"] = dict(
            shape=arr.shape, chunks=list(RADIX), order="row-major", dtype="little-endian float32"
        )
    return meta, files
