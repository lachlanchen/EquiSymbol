"""Admit a tablet from pixels alone. Keep the photograph distinct from its hypothesized signs."""

from __future__ import annotations
from pathlib import Path
import json
from hashlib import sha256

from PIL import Image, ImageOps

from radial.stream_material import Material
from radial.stream_locator import RegionLayer, order, detect, route, surface
from radial.stream_clay_context import restore
from radial.stream_capture import Capture
from radial.stream_folio import size_ok
from radial.stream_book_camera import Routes

ROOT = Path(__file__).resolve().parents[1]
QUALIFIED = "4be3238e27a81d72776a2dc7a18ee14af877995ebbdf929e89bb93377f2a5580"
CLASSIFICATION = "48e2b83390390dcbeedcb72732c735d655570958a87b29f2e9190995272e679f"


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("unrecognized local camera release")
    return json.loads(raw)


class Tablet:
    def __init__(self, reader, gate, layer, lexicon):
        self.reader = reader
        self.gate = gate
        self.layer = layer
        self.lexicon = lexicon

    @classmethod
    def load(cls, reader=None, *, root=ROOT, device="cpu"):
        public = Path(root) / "evidence/stream-v1/clay"
        private = Path(root) / ".local/stream-v1/clay"
        approval = checked(public / "material/result.json", QUALIFIED)
        decision = checked(public / "reading/result.json", CLASSIFICATION)
        if not (
            approval["qualified"]
            and decision["decision"]["use_context"]
            and decision["decision"]["beats_simple"]
        ):
            raise ValueError("No verified camera")
        settings = checked(public / "material/fit.json", approval["fit"])
        detector = checked(public / "study/fit.json", settings["locator"])
        signs = checked(
            public / "reading/fit.json",
            "5811f42539915a694c5454b90b4100d2e32816c2c45afdc64685934aaf70f8f2",
        )
        gate = Material.load(private / "material/material.json", expected=approval["screen"])
        layer = RegionLayer.load(
            reader,
            private / "study" / detector["chosen"] / "model.json",
            expected=detector["private_release"],
            device=device,
        )
        lexicon = restore(private / "reading/gallery", signs["model"]["bank"], device=device)
        return cls(reader, gate, layer, lexicon)

    @classmethod
    def attach(cls, agent, *, root=ROOT, device="cpu"):
        with agent.guard:
            camera = cls.load(agent.model.camera.reader, root=root, device=device)
            current = agent.camera.detector
            branches = getattr(current, "branches", (current,))
            if any(isinstance(x, (Tablet, RegionLayer)) for x in branches):
                raise ValueError("A clay camera is already loaded")
            agent.camera.detector = Routes(*branches, camera)
            return camera

    def inspect(self, photo):
        if not isinstance(photo, Image.Image) or not size_ok(*photo.size):
            raise ValueError("expected an image within the page budget")
        if not self.gate.accepts(photo):
            return None
        picture = ImageOps.exif_transpose(photo).convert("RGB")
        spots = order(detect(self.layer.model, picture), self.layer.threshold)
        if not route(spots, self.layer.threshold):
            return None
        return picture, surface(picture, spots)

    def __call__(self, photo):
        found = self.inspect(photo)
        if found is None:
            return None
        if self.reader is None:
            raise ValueError("use inspect() for the visual-only camera")
        picture, folio = found
        view = self.reader.emit(folio.project(), source="impressions")
        capture = Capture(view, folio, "tablet", photo, picture)
        capture.verify()
        return capture

    def signs(self, original):
        return self.lexicon.read(original)
