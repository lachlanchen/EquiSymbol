"""An image-answer head for one unmarked page and one visible question.

    python -m radial.stream_illustrator scan.png --ask 'Show the older forms' --out result

A shared instance can borrow the exact camera of a running stream_unified.Model.
The standalone reader omits both the language backbone and the dictionary.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import torch

from .glyph_steady import SteadyCamera
from .stream_actions import Alphabet, Spellings
from .stream_agent import Assistant
from .stream_answers import Composite, respond
from .stream_book_camera import BookOptics, Plate
from .stream_drawing import Pointer, Memory
from .stream_engine import HERE, paths, resolve
from .stream_folio import Folio, png
from .stream_exchange import dumps, loads, MAGIC
from .stream_raster import Tiles
from .stream_shelf import file_hash
from .stream_tape import Joint, Tape
from .stream_unified import IDENTITY, MOUNT, Layer

PREVIEW = "evidence/stream-v1/preview/camera.json"
CAMERA = "801ea2a03bb5b0243d4fd244fae727d638da44bace2d44f32a3c23c38462015c"
WEIGHTS = {
    "full": ("whole", "original", "487cbcc3bbb8076e6f316c8aed8cf2f354a5deeb02ce34002bad436068e6855c"),
    "search": ("pointer", "ink", "cd73de523d59f8ede9833c14fdedd65428f58a8e5fd00e22c1ac8edd8cc5744f"),
}


def verified(path, expected):
    raw = path.read_bytes()
    if not expected or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Changed asset manifest")
    return json.loads(raw)


def restore(books, root, name):
    if name not in WEIGHTS:
        raise ValueError("Unknown question weights")
    job, key, pin = WEIGHTS[name]
    model = verified(resolve(root, f"evidence/stream-v1/{job}/fit.json"), pin)["arms"][key]
    state = resolve(root, f".local/stream-v1/book-plates/{job}/{key}.safetensors")
    return Pointer.load(books, state, model["dim"], model["state"])


@dataclass(frozen=True)
class Viewfinder:
    camera: SteadyCamera
    tiles: Tiles
    inspect = Assistant.inspect

    @property
    def codec(self):
        return self.camera.reader.codec

    @classmethod
    def load(cls, root):
        card = verified(resolve(root, PREVIEW), CAMERA)
        a, hashes = card["assets"], card["bindings"]
        for asset in paths(card) - {a["locator"], card["language"]["file"]}:
            if file_hash(resolve(root, asset)) != hashes[asset]:
                raise ValueError("Unexpected optical weights")
        c = SteadyCamera.load(
            root=resolve(root, a["vision"]).parent,
            private=resolve(root, a["sign"]).parent,
            mode="spelling",
            stencil=resolve(root, a["stencil"]),
            expected=hashes[a["stencil"]],
            prior=resolve(root, a["prior"]),
            prior_sha=hashes[a["prior"]],
        ).eval()
        t = Tiles.load(resolve(root, a["palette"]).parent, expected=hashes[a["palette"]])
        return cls(c, t)


@dataclass(frozen=True)
class Illustration:
    prompt: Folio
    page: Plate | None
    head: str
    result: Composite | None
    visual: Folio
    tape: Tape
    status: str

    @property
    def projection(self):
        return self.visual.project()

    def receipt(self):
        return dict(
            head=self.head,
            status=self.status,
            projection=self.projection,
            question=self.prompt.fingerprint,
            bank=self.tape.bank_hash,
            vocabulary=self.tape.vocab,
            wire=hashlib.sha256(self.tape.words).hexdigest(),
            source=None if self.page is None else self.page.folio.fingerprint,
            carrier=self.visual.fingerprint,
            selection=self.result.receipt() if self.result is not None else None,
            # Estimated stage names are a separate optical output. The image
            # head never takes them as text, labels, or address numbers.
            hypotheses=None if self.page is None else self.page.audit(),
            evidence=[]
            if self.result is None
            else [
                dict(index=i, box=self.page.folio.cells[i].box, pixels=c.digest)
                for i, c in zip(self.result.indices, self.visual.cells, strict=True)
            ],
        )

    def write(self, dest):
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=False)
        record = self.receipt()
        files = {}

        def save(name, raw):
            (dest / name).write_bytes(raw)
            files[name] = hashlib.sha256(raw).hexdigest()

        if self.visual:
            for n, raw in enumerate(self.visual.pages(columns=8)):
                save("answer.png" if n == 0 else f"answer-{n}.png", raw)
            for i, c in enumerate(self.visual.cells):
                save(f"glyph-{i:03}.png", png(c.original()))
        save("answer.eqg", dumps(self.tape))
        for i, raw in enumerate(self.tape.bank.pages(columns=8)):
            save(f"bank-{i:03}.png", raw)
        record["files"] = files
        (dest / "answer.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return record


@dataclass(frozen=True)
class BoundPage:
    reader: Illustrator
    page: Plate | None
    memory: Memory | None

    @torch.inference_mode()
    def ask(self, question, *, edit=None):
        x = self.reader
        q = x.question(question)
        selection = None
        if self.memory is None:
            status = "no_column"
        else:
            selection = respond(self.memory, x.pointer.signals(q), edit=edit)
            status = "unresolved" if selection is None else "selected" if selection.indices else "empty"
        out = Folio(()) if selection is None else selection.visual.strip_labels()
        tape = x.joint.encode(out)
        verified = x.joint.read(tape)
        if out != verified.cells.strip_labels():
            raise RuntimeError("Image changed at the mixed boundary")
        return Illustration(q, self.page, x.name, selection, verified.cells, tape, status)


class Illustrator:
    def __init__(self, camera, books, pointer, name):
        self.camera = camera
        self.joint = camera.joint
        self.books = books
        self.pointer = pointer
        self.name = name

    @classmethod
    def load(cls, *, root=HERE, head="full"):
        root = Path(root)
        view = Viewfinder.load(root)
        joint = Joint(Alphabet.native(Spellings(view.tiles), view.codec))
        optics = BookOptics.load(view.camera, resolve(root, MOUNT), IDENTITY, root=root)
        return cls(Layer(view, joint, detector=optics), optics, restore(optics, root, head), head)

    @classmethod
    def attach(cls, agent, *, root=HERE, head="full"):
        if agent.books is None:
            raise ValueError("Load the shared model with books=True")
        return cls(agent.camera, agent.books, restore(agent.books, Path(root), head), head)

    def question(self, value):
        if isinstance(value, bytes) and value.startswith(MAGIC):
            value = loads(value, self.joint, pixels=2_000_000)
        cells = self.camera(value).folio.strip_labels()
        if not 0 < len(cells) <= 256:
            raise ValueError("Use a visible question of 1 to 256 cells")
        return self.joint.transfer(cells)[0].cells.strip_labels()

    @torch.inference_mode()
    def bind(self, scan):
        obs = scan if isinstance(scan, Plate) else self.camera(scan)
        if not isinstance(obs, Plate):
            return BoundPage(self, None, None)
        obs.verify()
        self.joint.transfer(obs.folio)
        return BoundPage(self, obs, self.pointer.bind(obs))

    def __call__(self, scan, question, *, edit=None):
        return self.bind(scan).ask(question, edit=edit)


def main():
    cli = argparse.ArgumentParser(
        description="Return original drawings on a photographed evolution chart."
    )
    cli.add_argument("scan", type=Path)
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--ask")
    g.add_argument("--question-image", type=Path)
    cli.add_argument("--head", choices=WEIGHTS, default="full")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ask = args.ask if args.ask is not None else args.question_image.read_bytes()
    answer = Illustrator.load(head=args.head)(args.scan.read_bytes(), ask)
    rec = answer.write(args.out)
    print(json.dumps(dict(status=rec["status"], evidence=rec["evidence"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
