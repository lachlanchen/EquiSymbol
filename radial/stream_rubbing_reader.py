"""Recognize a rubbing and carry the original signs alongside optional stroke hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageOps
from radial.stream_book_camera import Routes
from radial.stream_capture import Capture
from radial.stream_folio import Folio, size_ok
from radial.stream_material import Material
from radial.stream_plate_consensus import Consensus, ConsensusCamera
from radial.stream_rubbing_camera import RubbingCamera, admits, surface
from radial.stream_tablet_camera import checked
from radial.stream_tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
PREDICTION = "5debade8fece78c2116d8ba3f709e6327cd062da72896dc6c737de926f5b0ed0"
CONSENSUS = "009d0cdc173cd4c33ac6f46f592c1a92948b03efc7514f813f5a7b7b010637cb"
QUALITY = "d5ec0fcd3abce5c8afce80697b31a0d4d4319113effce41db9d9d1ca7cdb31b6"
CHOICE = "fbd099eccb94ff4a23e652f09223196887af7b4ea059ecf14b14cff45e5136e2"
SENSOR = "d9e0e9498127d31c7f41ad4568b74ebce35139f6ceb3e3192f6eefea6ff1556a"
TRACER = "83e3b5a91f8a8468a5d25950fe4c9fa813a059962b362dd18f2612f4cfb7a9fd"


@dataclass(frozen=True)
class Impression:
    """One unmodified source plane and a sequence with no proposed spellings."""

    plane: Image.Image
    signs: Folio
    score: float
    detail: bool
    admitted: bool


class Rubbing:
    def __init__(self, reader, gate, camera, brush):
        self.reader = reader
        self.gate = gate
        self.camera = camera
        self.brush = brush

    @classmethod
    def load(cls, reader=None, *, root=ROOT, device="cpu"):
        public = Path(root) / "evidence/stream-v1/tracing/whole"
        local = Path(root) / ".local/stream-v1/tracing/whole"
        s = checked(public / "consensus/traces/result.json", PREDICTION)
        release = checked(public / "consensus/traces/freeze.json", s["freeze"])
        d = checked(public / "consensus/result.json", CONSENSUS)
        emit = checked(public / "consensus/freeze.json", d["freeze"])
        c = checked(public / "consensus/selection.json", CHOICE)
        g = checked(public / "media/strips/result.json", QUALITY)
        gt = checked(public / "media/strips/freeze.json", g["freeze"])
        detector = checked(public / "media/strips/fit.json", SENSOR)
        locator = checked(public / "fit.json", c["fit"])
        if not (
            s["automatic"]
            and s["detector"] == CONSENSUS
            and d["automatic"]
            and d["gate"] == QUALITY
            and g["material_only"]
            and detector["eligible"]
            and emit["selection"] == CHOICE
            and gt["fit"] == SENSOR
            and release["fit"] == TRACER
            and release["camera"] == d["freeze"]
        ):
            raise ValueError("Incompatible or unqualified components")
        gate = Material.load(local / "media/strips/gate.json", expected=detector["weights"])
        base = RubbingCamera.load(local / "camera.json", expected=locator["camera"], device=device)
        v = c["choice"]
        camera = ConsensusCamera(base, Consensus(v["views"], v["fraction"], v["cut"]))
        return cls(reader, gate, camera, Tracer.load(TRACER, root=root, device=device))

    @classmethod
    def attach(cls, agent, *, root=ROOT, device="cpu"):
        with agent.guard:
            current = agent.camera.detector
            branches = getattr(current, "branches", (current,))
            if any(isinstance(b, cls) for b in branches):
                raise ValueError("Rubbing reader already present")
            branch = cls.load(agent.model.camera.reader, root=root, device=device)
            agent.camera.detector = Routes(branch, *branches)
            return branch

    def inspect(self, photo, *, requested=False):
        """Automatic routing may return None. Explicit inspection reports refusals as well."""
        if not isinstance(photo, Image.Image) or not size_ok(*photo.size):
            raise ValueError("A bounded page is required")
        value = self.gate.score(photo)
        positive = value >= self.gate.minimum
        if not requested and not positive:
            return None
        plane = ImageOps.exif_transpose(photo)
        spots, detail = self.camera.propose(plane)
        ok = positive and admits(spots)
        if not ok and not requested:
            return None
        return Impression(plane, surface(plane, spots), value, detail, ok)

    def __call__(self, photo):
        page = self.inspect(photo)
        if page is None:
            return
        if self.reader is None:
            raise ValueError("Use inspect() without the language model")
        view = self.reader.emit(page.signs.project(), source="impressions")
        capture = Capture(view, page.signs, "rubbing", photo, page.plane)
        capture.verify()
        return capture

    def draw(self, source):
        """Pure image prediction. Input rasters remain available as a separate object."""
        if isinstance(source, Capture):
            if source.kind != "rubbing":
                raise ValueError("Only a rubbing can be traced automatically")
            source.verify()
            source = source.folio
        elif isinstance(source, Impression):
            source = source.signs
        if not isinstance(source, Folio) or not len(source):
            raise ValueError("Missing original signs")
        result = self.brush.predict(source)
        if result.original.fingerprint != source.fingerprint or len(result.output) != len(source):
            raise RuntimeError("Unmatched stroke sequence")
        return result
