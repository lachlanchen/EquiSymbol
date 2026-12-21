"""A glyph identifies the page and a separate decision reads the requested direction."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from math import log
from time import perf_counter
import cv2
import numpy as np
import torch
from radial.stream_folio import Folio, Glyph, png
from PIL import Image
from . import ink, reading
from equisymbol.illustrated_release import POINTER_FIT
from equisymbol.gap_release import ASSIGNED, ATLAS
from equisymbol.read_gap import verified, ROOT
from . import illustrated_reading as base, square_lines as grid, gap_decision as g
from . import chronology, visible_subject as v, pictured_catalogue as m


@dataclass
class Fixation:
    record_detail: dict
    crop: object

    @property
    def stream(self):
        return Folio((self.crop,))

    def record(self):
        return self.record_detail


def located(line, context, image):
    """Compare each legible Han location with its own two-sided prediction."""
    if not line.accepts:
        raise ValueError("An accepted line is required")
    x = [context.palette.ids.get(cell.name, 0) for cell in line.cells]
    costs = context.unexpected([x], [line.serif], ("meaning",))["meaning"][0]
    unopened = grid.BASIC - len(context.palette.han)
    scores = [costs[j] + (0.0 if x[j] else log(unopened)) for j in line.positions]
    if not np.isfinite(scores).all():
        raise ValueError("Unstable proposal")
    j = line.positions[int(np.argmax(scores))]
    cell = line.cells[j]
    patch = line.stream(image).cells[j]
    history = dict(
        source="gap",
        site=j,
        box=list(cell.box),
        crop=patch.digest,
        line=line.record(),
        scores=scores,
        name=cell.name,
    )
    proposal = v.Proposal(cell.name, "fixation", "context", None, cell.best)
    return proposal, Fixation(history, patch)


class Heading:
    def __init__(self, detector, device="cpu"):
        self.point = detector
        palette = g.Palette.open(verified(ROOT / "atlas.npz", ATLAS))
        self.language = g.Context(palette, device)
        self.language.add(
            "meaning",
            verified(ROOT / "meaning.safetensors", ASSIGNED),
            list(range(palette.n)),
        )
        self.eye = grid.Camera(grid.dictionary(detector.alphabet, palette), device)

    def read(self, image):
        if image.mode != "RGB":
            raise ValueError("Expected question pixels")
        scan = self.eye.read(image)
        if scan.accepts:
            return located(scan, self.language, image)
        point = self.point.read(image)
        return v.from_point(point), point


@torch.inference_mode()
def compare(reader, image):
    """Predict just one bit from the picture. No opening, heading, text or answer input."""
    net = reader.net
    start = m.now(net)
    base, *tasks = m.prepare(reader.proc, image)
    codes = m.marks(reader.proc)
    memory = m.picture_memory.PictureMemory(net, base)
    middle = m.now(net)
    values = memory.read(tasks)
    direction = m.decision(values.logits.cpu().numpy(), codes)
    finish = m.now(net)
    clocks = dict(
        visual=base.planes[0].length,
        page=memory.size,
        cache_bytes=memory.bytes,
        positions=values.positions,
        image_s=middle - start,
        direction_s=finish - middle,
    )
    return direction, clocks


class Capture(reading.Input):
    """Keep a single photograph at its input size, including a restored one-cell packet."""

    def picture(self):
        return self.glyphs.cells[0].original().convert("RGB")


def source_of(frontend, parts):
    if len(parts) == 1 and isinstance(parts[0], (bytes, Image.Image)):
        im = ink.photo(parts[0] if isinstance(parts[0], bytes) else png(parts[0]))
        return Capture(reading.channel(Folio((Glyph.from_image(im),))).glyphs)
    value = frontend.compose(*parts)
    if (
        isinstance(value, reading.Input)
        and value.page is None
        and len(value.glyphs) == 1
    ):
        cell = value.glyphs.cells[0]
        if cell.width >= 64 and cell.height >= 64 and value.spelling() is None:
            return Capture(value.glyphs)
    return value


class Reader:
    """The illustrated branch never passes the name to the ordering model."""

    def __init__(
        self, frontend, dictionary, edition, policy, *, device="cpu", controls=False
    ):
        if policy not in ("local", "deferred") or (policy == "local") != (
            frontend.net is None
        ):
            raise ValueError("Incompatible source of direction")
        pointer, self.caption, self.direction = base.optics(
            POINTER_FIT, small=controls or policy == "local"
        )
        self.reader = frontend
        self.heading = Heading(pointer, device)
        self.book = dictionary
        self.edition = edition
        self.policy = policy
        self.controls = controls
        parts = dict(
            frontend.about["components"],
            subject=base.count(pointer.network),
            attention=base.count(self.heading.language.readers["meaning"][0]),
            caption=base.count(self.caption),
            order=base.count(self.direction),
        )
        self.about = dict(
            frontend.about,
            components=parts,
            parameters=sum(parts.values()),
            illustrated_path="gap-" + self.policy,
        )

    @torch.inference_mode()
    def ask(self, *parts):
        with self.reader.lock:
            started = perf_counter()
            source = source_of(self.reader, parts)
            photo = source.picture()
            proposal, point = self.heading.read(photo)
            fixed = perf_counter()
            letters, table, status = base.selected(self.book, proposal)
            selected = perf_counter()
            external = False
            details = {}
            reply = None
            if table is None:
                direction = base.unavailable()
            else:
                if self.policy == "local":
                    direction = self.direction.read(photo)
                else:
                    direction, details = compare(self.reader, photo)
                    external = True
                seen = chronology.observe(self.caption, table)
                reply = chronology.write(table, seen, direction["reverse"])
            details.update(
                fixation_s=fixed - started,
                selection_s=selected - fixed,
                complete_s=perf_counter() - started,
            )
            vote = base.vote(proposal, point, direction, details)
            view = m.Readout(proposal, letters, direction, details)
            details = dict(self.about, called_general=external)
            return v.Answer(
                details, source, view, status, table, reply, vote, self.edition
            )


@contextmanager
def opened(policy="local", edition="commons", device="0", folder=None):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with base.atlas_book.open_book(edition) as book:
        if policy == "local":
            yield Reader(base.OpticalInput(), book, edition, policy)
        elif policy == "deferred":
            from equisymbol import sightline_model

            with sightline_model.opened(device, folder, arm="original") as reader:
                yield Reader(reader, book, edition, policy, device=reader.net.device)
        else:
            raise ValueError("Use local or deferred")
