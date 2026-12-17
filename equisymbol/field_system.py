"""One frozen visual language model for scans, paragraphs and direct mark streams.

Use read() for a single image question. open() keeps original marks, geometry
and a working layer for follow-ups and interventions. Both interfaces return
source evidence independently of the success of the final spelling step.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
from safetensors.torch import load
import torch

from radial.stream_folio import Folio, Glyph, TAG
from radial.stream_unlabelled_reader import CAMERA_SHA
from . import scan_plane
from .context_words import WordLanguage
from .evidence import EvidenceReader, Policy
from .one_field import CORRECTIONS, ROUTER, Document, Layout
from .page_flow import FlowReader
from .reading_session import Session
from .scan import ScanReader, Sheet
from .scan_vision import Detector
from .visual_features import Camera


FORMAT = "one-field/1"
WEIGHTS = ("body", "pen", "lines", "detect", "words", "directions", "corrections", "layout")
FAILED = (
    "No detected centers",
    "Excessive crop count or area",
    "No valid sequence of lines",
    "Invalid or excessive line detections",
    "No visible line",
    "Image band exceeds limit",
    "Page too wide",
    "Supply one photograph up to 32 megapixels",
    "Use a photograph of at most 24 MiB",
)


@dataclass(frozen=True)
class View:
    """A single routing decision. A direct stream has no layout score."""

    camera: str
    source: object
    logit: float | None = None


def _marks(image):
    if image.mode not in ("RGB", "RGBA") or image.width < 10 or image.height < 10:
        return None
    tag = image.crop((0, 0, 4, 2)).convert("RGBA").tobytes()
    if tag == TAG.tobytes():
        return Folio.read(image)
    return None


def interpret(source, router):
    """Only the visual frame marker identifies a field. Never consult image metadata for a name."""
    if isinstance(source, Sheet):
        return View("scan", source)
    if isinstance(source, Image.Image):
        marks = _marks(source)
    elif isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01")):
        marks = None
        if source.startswith(b"\x89PNG\r\n\x1a\n"):
            with Image.open(BytesIO(source)) as image:
                if not 0 < image.width * image.height <= 72_000_000:
                    raise ValueError("Excessive picture area")
                marks = _marks(image)
    else:
        return View("marks", source)
    if marks is not None:
        return View("marks", marks)
    logit = router.measure(source)
    return View("scan" if logit > 0 else "lines", source, logit)


def _state(network, offered):
    expected = network.state_dict()
    if expected.keys() != offered.keys() or any(
        v.shape != expected[k].shape or v.dtype != expected[k].dtype or not torch.isfinite(v).all()
        for k, v in offered.items()
    ):
        raise ValueError("Incomplete network")
    network.load_state_dict(offered, strict=True)
    return network.eval().requires_grad_(False)


def _assets(manifest, checksum):
    manifest = Path(manifest).resolve()
    raw = manifest.read_bytes()
    if not checksum or sha256(raw).hexdigest() != checksum:
        raise ValueError("Unknown visual language model")
    spec = json.loads(raw)
    if (
        spec.get("format") != FORMAT
        or spec["eye"] != CAMERA_SHA
        or spec["printed"] != scan_plane.signature(scan_plane.atlas())
    ):
        raise ValueError("Wrong picture vocabulary or eye")
    files = spec["files"]
    expected = set(WEIGHTS) | ({"table"} if "table" in files else set())
    if set(files) != expected:
        raise ValueError("Unexpected components")
    links = {}
    for k, item in files.items():
        path = Path(item["path"])
        if path.is_absolute():
            raise ValueError("Expected relative model paths")
        path = (manifest.parent / path).resolve(strict=True)
        if path.stat().st_size != item["bytes"] or path in [p for p, d in links.values()]:
            raise ValueError("Wrong file size or duplicate asset")
        links[k] = (path, item["sha256"])
    return spec, links


def _unknown(reason):
    return dict(status=reason, stop="missing", text="", unknown=[])


def _quotation(response):
    spelling = response.spelling()
    return dict(
        status="ok",
        stop="interval",
        text=spelling.text,
        unknown=list(spelling.holes),
        start=response.left,
        end=response.right,
        probability=response.probability,
        original=response.evidence,
        visual=response.visual,
        locations=response.boxes,
    )


class _SharedSession(Session):
    """Interactive prompts borrow the same model, attention weights and camera."""

    def __init__(self, lines):
        self.model = lines.language
        self.soft = True
        self.engine = EvidenceReader(lines, Policy("always", None))


@dataclass(frozen=True)
class Open:
    model: OneField
    camera: str
    logit: float | None
    native: object

    def __len__(self):
        return len(self.native)

    def replace(self, index, glyph: Glyph | None):
        """Return a new layer. None restores the observation at this address."""
        if isinstance(self.native, Sheet):
            if glyph is None:
                if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self):
                    raise ValueError("Address out of bounds")
                result = replace(
                    self.native, changes=tuple(c for c in self.native.changes if c[0] != index)
                )
            else:
                result = self.native.change(index, glyph)
        else:
            result = self.native.replace(index, glyph)
        return replace(self, native=result)

    def slice(self, start, end, *, original=False):
        if isinstance(self.native, Sheet):
            return self.native.slice(start, end)["original" if original else "visual"]
        return self.native.field.stream(start, end, proposed=not original)

    def pieces(self, limit=256, *, original=False):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Expected one to 1024 glyphs")
        for start in range(0, len(self), limit):
            yield self.slice(start, min(len(self), start + limit), original=original)

    @torch.inference_mode()
    def ask(self, question):
        if isinstance(self.native, Sheet):
            return self.model.scans.ask(question, self.native)
        return _quotation(self.native.ask(question).answer)

    def write(self, question, *, start=0, end=None, maximum=128, pictures_only=False):
        source = self.slice(start, len(self) if end is None else end)
        return self.model.language.write(
            question, source=source, maximum=maximum, pictures_only=pictures_only
        )

    def complete(self, sites, *, start=0, end=None, pictures_only=False):
        source = self.slice(start, len(self) if end is None else end)
        return self.model.language.complete(source, sites, pictures_only=pictures_only)


class OneField:
    """Single-owner inference. No original-language or vision teacher is required."""

    def __init__(self, language, scans, layout, *, capture=False):
        if scans.net.base is not language.context.layer or scans.context.eye is not language.context.eye:
            raise ValueError("All readers and the writer must share one eye and language model")
        if not isinstance(scans.net, Document) or not isinstance(layout, Layout):
            raise TypeError("Need both the spatial corrections and the layout gate")
        self.language, self.scans, self.layout = language, scans, layout
        self.lines = FlowReader(language, capture=capture)
        self.device = self.lines.device
        self.sessions = None
        self.inventory()

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", capture=False):
        """Restore only authenticated model components. Bind the checksum outside the model directory."""
        spec, links = _assets(manifest, checksum)

        def weights(name):
            path, pin = links[name]
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != pin:
                raise ValueError("Wrong weight file " + name)
            return load(raw)

        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            language = WordLanguage.load(
                *links["body"],
                *links["pen"],
                certificate=spec["certificate"],
                camera=links["lines"],
                table=links.get("table"),
                device=device,
            )
            corrections = Document(language.context.layer).to(device)
            corrections.assign(weights("corrections")).eval().requires_grad_(False)
            layout = _state(Layout(), weights("layout")).to(device)
            locator = _state(Detector(), weights("detect")).to(device)
            words = _state(Camera(), weights("words")).to(device)
            directions = weights("directions")
            if directions.keys() != {"ink"}:
                raise ValueError("Expected the learned scan directions")
            scans = ScanReader(
                corrections, language.context.eye, locator, words, directions["ink"].to(device)
            )
            result = cls(language, scans, layout, capture=capture)
            if result.inventory()["parameters"] != spec["parameters"]:
                raise ValueError("Parameter count changed")
            return result

    def inventory(self):
        paragraph = self.language.inventory()
        scan = self.scans.inventory()
        modules = dict(
            eye=self.language.context.eye,
            body=self.language.context.layer,
            writer=self.language.writer.writer.model,
            line_camera=self.language.layer.eye.net,
            layout=self.layout,
            detector=self.scans.detector,
            word_camera=self.scans.camera,
        )
        if any(m.training for m in modules.values()) or self.scans.net.training:
            raise ValueError("Expected an inference checkpoint")
        groups = {name: tuple(m.parameters()) for name, m in modules.items()}
        groups["residuals"] = tuple(self.scans.net.additional().values())
        totals = {k: sum(p.numel() for p in params) for k, params in groups.items()}
        items = [p for params in groups.values() for p in params]
        if any(p.requires_grad or p.device != self.device for p in items):
            raise ValueError("Live or misplaced weights")
        buffers = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in items}
        if (
            len(buffers) != len(items)
            or totals["layout"] != ROUTER
            or totals["residuals"] != CORRECTIONS
        ):
            raise ValueError("Unexpected storage sharing")
        count = sum(totals.values())
        extra = scan["components"]
        expected = paragraph["total"] + extra["detector"] + extra["camera"] + CORRECTIONS + ROUTER
        if count != expected:
            raise ValueError("Inconsistent weight inventory")
        return dict(
            parameters=count,
            counts=totals,
            storage_bytes=sum(buffers.values()),
            lines=paragraph,
            scan=scan,
            auxiliary=self.lines.aux_bytes,
        )

    def route(self, source):
        return interpret(source, self.layout)

    def open(self, source):
        view = self.route(source)
        if view.camera == "scan":
            data = self.scans.prepare(view.source)
        else:
            if self.sessions is None:
                self.sessions = _SharedSession(self.lines)
            data = self.sessions.open(view.source)
        return Open(self, view.camera, view.logit, data)

    @torch.inference_mode()
    def read(self, question, source, *, erased=False):
        """Return the answer picture, optional spelling, route and original coordinates."""
        return self.read_view(question, self.route(source), erased=erased)

    @torch.inference_mode()
    def read_view(self, question, view: View, *, erased=False):
        """Receive an existing camera decision. A scan may contain previously measured marks."""
        if not isinstance(view, View) or view.camera not in ("marks", "scan", "lines"):
            raise ValueError("Invalid observation type")
        if view.camera == "marks":
            if erased:
                raise ValueError("The erasure control takes a page image")
            result = self.open(view.source).ask(question)
        elif view.camera == "scan":
            result = self.scans.ask(question, view.source, erased=erased)
        else:
            q = self.lines.model.prepare(question)
            try:
                obs = self.lines.observe(q, view.source, controls=False)
            except ValueError as err:
                if str(err) not in FAILED:
                    raise
                result = _unknown(str(err))
            else:
                result = (
                    _unknown("width")
                    if obs.head is None
                    else _quotation(obs.answer(self.lines.attention, "runs", erase=erased))
                )
        return dict(camera=view.camera, logit=view.logit, **result)
