"""Query a shelf of anonymous signs. A name is never a replacement for an image."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .stream_folio import Glyph, Folio
from .stream_example_bank import one
from .stream_sign_index import (
    BlockHead,
    PictureIndex,
    PRINT,
    READINGS,
    ranking,
    raster,
    unit,
    load_eye,
)
from .stream_shelf import file_hash

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("evidence/stream-v1/heritage/oracle/eyes/interface")
INSTALL = OUTPUT / "index.json"
BOOK = Path(".local/stream-v1/heritage/oracle/HUST-OBC.zip")


def bound(root, name, pin):
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not pin or file_hash(p) != pin:
        raise ValueError("Missing or damaged local sign asset")
    return p


@dataclass(frozen=True)
class Choice:
    indices: tuple[int, ...]
    scores: tuple[float, ...]
    probability: float
    threshold: float | None

    @property
    def accepted(self):
        return bool(self.indices) and self.threshold is not None and self.probability >= self.threshold

    def as_dict(self):
        return dict(
            ids=list(self.indices),
            scores=list(self.scores),
            confidence=self.probability,
            cutoff=self.threshold,
            accepted=self.accepted,
        )


@dataclass(frozen=True)
class Comparison:
    source: Glyph
    historical: float
    image: Choice
    letter: Choice
    ordinal: int | None = None
    blob: bytes | None = None
    example: Glyph | None = None
    candidates: tuple[str, ...] = ()

    @property
    def answer(self) -> Glyph:
        if self.image.accepted and self.example is not None:
            return self.example
        return self.source

    @property
    def pair(self) -> Folio:
        return Folio((self.source,) if self.example is None else (self.source, self.example))

    def report(self):
        return dict(
            input_pixels=self.source.digest,
            status="matched"
            if self.image.accepted
            else "input_retained"
            if self.example is not None
            else "empty",
            historical=self.historical,
            image=self.image.as_dict(),
            literal=self.letter.as_dict(),
            proposed=list(self.candidates),
            name=self.candidates[0] if self.letter.accepted else None,
            example=dict(
                slot=self.ordinal,
                pixels=self.example.digest,
                bytes=sha256(self.blob).hexdigest(),
            )
            if self.example is not None
            else None,
            output_pixels=self.answer.digest,
        )


def choice(indices, scores, confidence, cutoff):
    if len(indices) != len(scores) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid optical result")
    return Choice(
        tuple(int(i) for i in indices), tuple(float(s) for s in scores), float(confidence), cutoff
    )


class Volume:
    """One optional eye for optical comparison, independent of any language decoder."""

    def __init__(self, eye, shelf, head, names, examples, cuts):
        if set(cuts) != {"image", "letter"} or any(
            t is not None and (not math.isfinite(t) or not 0 <= t <= 1) for t in cuts.values()
        ):
            raise ValueError("Invalid decision bounds")
        self.eye = eye
        self.shelf = shelf
        self.head = head if head is None or isinstance(head, BlockHead) else unit(head)
        if len(names) != (
            0 if head is None else len(head.codes) if isinstance(head, BlockHead) else len(head)
        ):
            raise ValueError("Incomplete spelling table")
        self.names = tuple(names)
        self.get = examples
        self.cuts = cuts
        self.archive = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.archive is not None:
            self.archive.close()

    @classmethod
    def load(cls, pin, *, root=ROOT, device="cpu", pictures_only=False):
        root = Path(root).resolve()
        spec = json.loads(bound(root, INSTALL, pin).read_bytes())
        if spec["schema"] != 1 or spec["selection"] not in ("native-1", "guided-1"):
            raise ValueError("Unexpected release")
        omit = {"names", "directions"} if pictures_only else set()
        paths = {
            k: bound(root, v["file"], v["sha256"]) for k, v in spec["files"].items() if k not in omit
        }
        if (set(paths) | omit) != {"eye", "index", "directions", "names", "archive"} or paths[
            "archive"
        ] != (root / BOOK).resolve():
            raise ValueError("Unexpected asset set")
        with np.load(paths["index"], allow_pickle=False) as a:
            shelf = PictureIndex(a["features"], a["sizes"])
            ordinal = a["ordinal"].copy()
            source = a["source"].copy()
            if not pictures_only:
                ix = a["class_order"].copy()
        n = len(shelf.keys)
        if (
            source.shape != (n,)
            or source.dtype != "V32"
            or ordinal.shape != (n,)
            or ordinal.dtype.kind not in "iu"
        ):
            raise ValueError("Unexpected display index")
        if len(set(ordinal)) != n or (ordinal < 0).any() or len(shelf.sizes) != spec["categories"]:
            raise ValueError("Bad picture slots")
        if pictures_only:
            names, head = (), None
        else:
            if (
                ix.shape != (READINGS,)
                or ix.dtype.kind not in "iu"
                or (ix < 0).any()
                or len(set(ix)) != READINGS
            ):
                raise ValueError("Invalid spelling index")
            names = json.loads(paths["names"].read_bytes())
            if (
                len(names) != READINGS
                or len(set(names)) != READINGS
                or not all(isinstance(c, str) and len(c) == 1 for c in names)
            ):
                raise ValueError("Invalid identity table")
            if spec["mode"] == "short":
                head = BlockHead.load(paths["directions"], spec["files"]["directions"]["sha256"])
            elif spec["mode"] == "literal":
                head = np.load(paths["directions"], allow_pickle=False)[ix]
            else:
                raise ValueError("Unknown spelling table")
        eye = load_eye(paths["eye"], spec["files"]["eye"]["sha256"], device)
        book = ZipFile(paths["archive"])
        try:
            members = book.infolist()
            if ordinal.max() >= len(members):
                raise ValueError("Missing examples")

            def fetch(i):
                if not 0 <= i < n:
                    raise ValueError("Example index out of range")
                member = members[int(ordinal[i])]
                if member.is_dir() or not 0 < member.file_size <= 40_000_000:
                    raise ValueError("Invalid example")
                raw = book.read(member)
                if sha256(raw).digest() != bytes(source[i]):
                    raise ValueError("Wrong example")
                return raw

            reader = cls(eye, shelf, head, names, fetch, spec["cuts"])
            reader.archive = book
            reader.spec = spec
            return reader
        except BaseException:
            book.close()
            raise

    @torch.inference_mode()
    def read(self, value, *, joint=None):
        src = one(value, joint)
        try:
            image = raster(src)
        except ValueError:
            return Comparison(
                src,
                0.0,
                choice((), (), 0.0, self.cuts["image"]),
                choice((), (), 0.0, self.cuts["letter"]),
            )
        z, k = self.eye.see(image)
        z = z.cpu().numpy()
        h = float(k.double().softmax(-1)[0, :PRINT].sum().clamp(0, 1))
        ids, d, p, ref = self.shelf.search(z)
        image_vote = choice(ids[0], d[0], p[0] * h, self.cuts["image"])
        i = int(ref[0])
        a = int(self.shelf.starts[ids[0, 0]])
        if not a <= i < a + self.shelf.sizes[ids[0, 0]]:
            raise ValueError("Example outside its selected group")
        blob = self.get(i)
        sample = one(blob)
        if self.head is None:
            return Comparison(src, h, image_vote, choice((), (), 0.0, None), i, blob, sample)
        if isinstance(self.head, BlockHead):
            scores = self.head.scores(z)
        else:
            scores = np.einsum("ik,jk->ij", unit(z), self.head, optimize=False)
        char, logits, q = ranking(scores)
        label = choice(char[0], logits[0], q[0] * h, self.cuts["letter"])
        return Comparison(
            src, h, image_vote, label, i, blob, sample, tuple(self.names[j] for j in label.indices)
        )
