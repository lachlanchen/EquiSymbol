"""Answer from original ink. The optional spelling path starts after selection.

A page is an uncut image. A request is typed text, an image of the question or
the visible rendering of an intervened glyph stream. A source span is forced
whenever proposals exist, so the posterior is conditional on that assumption.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import threading

import numpy as np
from PIL import Image, ImageOps
import torch

from radial.stream_folio import Folio, Glyph, png
from . import scan_pixels as px, scan_plane as plane, scan_vision as sv
from . import ink_pointer as ip, visual_trace as trace


@dataclass(frozen=True)
class Regions:
    boxes: np.ndarray
    lines: np.ndarray
    scores: np.ndarray

    def __len__(self):
        return len(self.boxes)

    def __post_init__(self):
        n = len(self)
        if (
            self.boxes.shape != (n, 4)
            or self.lines.shape != (n,)
            or self.scores.shape != (n,)
            or np.any(self.boxes[:, :2] < 0)
            or np.any(self.boxes[:, 2:] <= self.boxes[:, :2])
            or not np.isfinite(self.scores).all()
            or np.any((self.scores < 0) | (self.scores > 1))
        ):
            raise ValueError("Incomplete detector measurement")


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    log_mass: float


@dataclass(frozen=True)
class Words:
    """One immutable answer with two optional glyph views."""

    original: Folio
    divided: Folio
    reading: Folio
    boxes: tuple
    owner: tuple
    uncertain: tuple
    coordinates: tuple

    def spelling(self):
        if not len(self.reading):
            return ""
        return plane.terminal(plane.project(self.reading.cells, unknown=self.uncertain))

    def text(self):
        # unknown pictures have no automatic spelling, but remain in both ink views
        return self.spelling().replace(plane.UNKNOWN, "").strip()


def detect(detector, ink):
    device = next(detector.parameters()).device
    image = torch.from_numpy(px.view(ink)).to(device).float() / 255
    heat, extents = detector(image[None])
    proposed, scores = sv.decode(heat[0], extents[0], threshold=0.45)
    boxes, keep = px.restore(ink, proposed)
    order, lines = sv.reading_order(boxes[keep])
    return Regions(boxes[keep][order], lines, scores[keep][order])


def selected(regions, start, end):
    if not 0 <= start < end <= len(regions) or end - start > ip.LENGTHS:
        raise ValueError("Expected one legal word interval")
    return tuple(tuple(map(int, row)) for row in regions.boxes[start:end])


def original(source, boxes):
    cells = []
    for box in boxes:
        lft, top, rgt, bottom = box
        if not (0 <= lft < rgt <= source.width and 0 <= top < bottom <= source.height):
            raise ValueError("Original word falls outside the scan")
        cells.append(Glyph.from_image(source.crop(box)))
    return Folio(tuple(cells))


def recognize(camera, directions, ink, regions, i, j):
    """Crop only the already selected words."""
    images = px.bands(ink, regions.boxes[i:j])
    device = next(camera.parameters()).device
    bands = torch.from_numpy(images).to(device).float() / 255
    runs, prob = sv.identify(sv.law(camera, bands, directions))
    return sv.Words(
        regions.boxes[i:j], regions.lines[i:j], regions.scores[i:j], runs, prob
    )


def subdivide(image, original_words, chosen, align, atlas):
    # Numeric addresses index the physical alphabet. A missing path returns
    # the entire unnamed word. Blank words are never deleted.
    divided = []
    reading = []
    owner = []
    uncertain = []
    coords = []
    for i, box in enumerate(chosen):
        if i:
            reading.append(atlas[0])
        a, b = align.boundaries[i : i + 2]
        if a == b:
            cell = original_words.cells[i]
            uncertain.append(len(reading))
            reading.append(cell)
            divided.append(cell)
            coords.append(box)
            owner.append(i)
        else:
            inner = tuple(tuple(map(int, row)) for row in align.locations[a:b])
            slices = original(image, inner)
            for k, cell in enumerate(slices.cells):
                reading.append(atlas[int(align.runs[a + k, 3])])
                divided.append(cell)
                coords.append(inner[k])
                owner.append(i)
    return Words(
        original_words,
        Folio(tuple(divided)),
        Folio(tuple(reading)),
        chosen,
        tuple(owner),
        tuple(uncertain),
        tuple(coords),
    )


def source_image(raw):
    if not isinstance(raw, bytes) or len(raw) > 32 << 20:
        raise ValueError("Expected one encoded image of at most 32 MiB")
    with Image.open(BytesIO(raw)) as im:
        if not (
            min(im.size) >= 16
            and max(im.size) <= 16384
            and im.width * im.height <= 32_000_000
        ):
            raise ValueError("An answer must fit in the glyph carrier")
        return ImageOps.exif_transpose(im).convert("RGBA")


def paper(image):
    out = Image.new("RGB", image.size, "white")
    out.paste(image, mask=image.getchannel("A"))
    return out


def strip(folio, width=960, height=40):
    """Lay out the visible input alone. No identity, UTF-8 metadata or spacing oracle."""
    if (
        not isinstance(folio, Folio)
        or not 1 <= len(folio) <= 8192
        or not (96 <= width <= 2048 and 16 <= height <= 96)
    ):
        raise ValueError("Expected a nonempty, bounded picture stream")
    cells = []
    x = y = 16
    widest = 0
    for glyph in folio.cells:
        w = max(1, min(width - 32, round(height * glyph.width / glyph.height)))
        if x + w > width - 16 and x > 16:
            widest = max(widest, x + 16)
            x = 16
            y += height + 6
        if (y + height + 16) * width > 32_000_000:
            raise ValueError("Split this long glyph stream")
        cells.append((x, y, w, glyph))
        x += w
    canvas = Image.new(
        "RGBA", (max(128, widest, x + 16), max(96, y + height + 16)), "white"
    )
    for x, y, w, g in cells:
        tile = g.original().resize((w, height), Image.Resampling.LANCZOS)
        canvas.alpha_composite(tile, (x, y))
    return png(canvas.convert("RGB"))


@dataclass
class Page:
    origin: Image.Image
    optical: np.ndarray
    proposals: Regions
    frame: trace.Frame | None
    layout: torch.Tensor
    valid: torch.Tensor
    binding: str


class Reader:
    def __init__(self, proc, vision, detector, camera, directions, heads):
        (
            self.proc,
            self.vision,
            self.detector,
            self.camera,
            self.directions,
            self.heads,
        ) = proc, vision, detector, camera, directions, heads
        self.device = vision.device
        self.lock = threading.RLock()
        if not heads or any(k != head.arm for k, head in heads.items()):
            raise ValueError("Named trained pointer required")
        if (
            detector.training
            or camera.training
            or any(x.training for x in heads.values())
        ):
            raise ValueError("Use frozen models")

    def inventory(self, arm):
        def count(net):
            return sum(x.numel() for x in net.parameters())

        a = dict(
            backbone=count(self.vision.trunk),
            pointer=count(self.heads[arm]),
            detector=count(self.detector),
            optional_camera=count(self.camera),
        )
        return a | dict(total=sum(a.values()), fixed_directions=self.directions.numel())

    @torch.inference_mode()
    def open(self, raw):
        if isinstance(raw, Folio):
            raw = strip(raw, width=1504)
        rgba = source_image(raw)
        rgb = paper(rgba)
        ink = px.picture(rgb)
        regions = detect(self.detector, ink)
        if len(regions) > 4096:
            raise OverflowError("More than 4,096 proposals")
        index = None
        if len(regions):
            page = trace.prepare_page(self.proc, rgb)
            index = self.vision.encode(page, regions.boxes, ink.shape)
            if not torch.isfinite(trace.unpack(index.words)).all().item():
                raise ArithmeticError("Invalid page state")
        measurements = ip.geometry(
            regions.boxes, regions.lines, regions.scores, ink.shape
        )
        return Page(
            rgba,
            ink,
            regions,
            index,
            measurements[None].to(self.device),
            torch.ones((1, len(regions)), device=self.device, dtype=torch.bool),
            sha256(raw).hexdigest(),
        )

    @torch.inference_mode()
    def select(self, page, question):
        """Choose visual intervals for every loaded reader. No spelling detour."""
        if page.frame is None:
            return {arm: None for arm in self.heads}
        if isinstance(question, Folio):
            question = strip(question)
        part = trace.prepare_question(self.proc, question)
        suffix = self.vision.query(page.frame, [part])
        if not torch.isfinite(trace.unpack(suffix.summary)).all().item():
            raise ArithmeticError("Invalid question state")
        request = ip.Request(
            page.layout,
            page.valid,
            page.frame.words[None],
            suffix.attention[None],
            suffix.summary[None],
        )
        found = {}
        for name, net in self.heads.items():
            active = (
                request if name != "geometry" else ip.Request(page.layout, page.valid)
            )
            starts, ends, weight = net(active).mode()
            if not torch.isfinite(weight).all().item():
                raise ArithmeticError("Nonfinite pointer probability")
            found[name] = Match(
                int(starts.item()), int(ends.item()), float(weight.item())
            )
        return found

    @torch.inference_mode()
    def output(self, page, match, *, spell=True):
        if match is None:
            if page.frame is not None:
                raise ValueError("Missing answer on nonempty page")
            return Words(Folio(()), Folio(()), Folio(()), (), (), (), ())
        start, end = match.start, match.end
        boxes = selected(page.proposals, start, end)
        observed = original(page.origin, boxes)
        if not spell:
            return Words(observed, Folio(()), Folio(()), boxes, (), (), ())
        align = recognize(
            self.camera, self.directions, page.optical, page.proposals, start, end
        )
        return subdivide(page.origin, observed, boxes, align, plane.atlas())

    def answer(self, raw, question, arm="visual", *, spell=True):
        with self.lock:
            page = self.open(raw)
            result = self.select(page, question)[arm]
            return result, self.output(page, result, spell=spell)
