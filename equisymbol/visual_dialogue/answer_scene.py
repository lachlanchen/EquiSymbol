"""Locate source ink using a just-written answer and the writer's own spatial field."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
import numpy as np
import torch
from PIL import Image, ImageDraw

from radial.stream_folio import Folio, Glyph, png
from .. import read_conditional_ink as camera
from . import (
    answer_region as region,
    conditional_map as field,
    exchange,
    ink,
    print_location,
    reading,
    regional_evidence,
    survey,
)

WARNING = "This is the region the model selected. It may be wrong, even if the answer reads well."


def digest(data):
    return sha256(data).hexdigest()


def photograph(value):
    """Preserve stored coordinates for photo files and for reused answer marks."""
    if isinstance(value, bytes):
        with Image.open(BytesIO(value)) as im:
            if im.format == "MPO" and im.tell() == 0:
                return camera.input_image(im)
    if isinstance(value, reading.Input):
        if value.page is None and len(value.glyphs) == 1:
            return camera.input_image(value.glyphs.cells[0].original())
        return camera.input_image(value.picture())
    return camera.page_image(value)


def overview(im):
    if im.width * im.height <= 32_000_000:
        return im
    scale = math.sqrt(32_000_000 / (im.width * im.height))
    return im.resize(
        tuple(max(1, math.floor(n * scale)) for n in im.size), Image.Resampling.LANCZOS
    )


def printed(question):
    # Spelling can be recovered only by registration against the canonical ink.
    # Do not recompose a picture of a question, or a strip with an unfamiliar glyph.
    from .shared_reader import SUFFIX

    s = question.spelling()
    return (
        (reading.take(s + SUFFIX), True)
        if s and not s.endswith(SUFFIX)
        else (question, False)
    )


def location(boxes, size, mass, atoms, device):
    """The same full affinity as search_ink.log_map at each dense candidate."""
    if (
        atoms.shape != (len(mass), 4)
        or not np.isclose(mass.sum(), 1.0)
        or mass.min() < 0
    ):
        raise ArithmeticError("Invalid spatial distribution")
    x = torch.as_tensor(boxes / np.tile(size, 2), device=device, dtype=torch.float64)
    y = torch.as_tensor(atoms, device=device, dtype=torch.float64)
    p = torch.as_tensor(mass, device=device, dtype=torch.float64)
    u = (y[:, :2] + y[:, 2:]) * 0.5
    w = y[:, 2:] - y[:, :2]
    parts = []
    for b in x.split(2048):
        v = (b[:, :2] + b[:, 2:]) * 0.5
        h = b[:, 2:] - b[:, :2]
        d = 2 * (v[:, None] - u).abs() / (h[:, None] + w + 0.04)
        shape = 0.45 * torch.log((h[:, None] + 0.012) / (w + 0.012)).abs()
        part = torch.exp(-2 * (d + shape).sum(2))
        parts.append(torch.log(0.001 + (part * p).sum(1)))
    out = torch.cat(parts).cpu().numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite affinity")
    return out


def select(scene, reply, affinity):
    base = scene.blank.astype(np.float64)
    cue = reply.astype(np.float64)
    map_only = base + 1.35 * affinity
    combined = (base + cue) + 1.35 * affinity

    def winner(values):
        j, margin = field.gap(values)
        return dict(
            choice=j,
            site=int(scene.ids[j]),
            box=scene.boxes[j].tolist(),
            margin=float(margin),
        )

    return winner(combined), winner(map_only)


def marked(pic, box):
    copy = pic.copy()
    x, y, r, b = box
    pen = ImageDraw.Draw(copy)
    w = max(1, round(max(copy.size) / 480))
    pen.rectangle([x - w, y - w, r - 1 + w, b - 1 + w], outline="white", width=2 * w)
    pen.rectangle([x, y, r - 1, b - 1], outline="#cf1748", width=w)
    copy.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
    return copy


@dataclass(frozen=True)
class Return:
    question: reading.Input
    printed: reading.Input
    page: Image.Image
    answer: object
    evidence: Folio
    trace: dict
    about: dict

    def export(self):
        files = survey.retain(self.answer, final=True)
        files["request.png"] = png(self.printed.picture())
        files["question.png"] = png(self.question.picture())
        files["page.png"] = png(self.page)
        mark = self.evidence.cells[0]
        files["evidence.png"] = png(mark.original())
        files["evidence.eqg"] = camera.packet(self.evidence)
        files["marked.png"] = png(marked(self.page, self.trace["box"]))
        for key, value in self.question.assets().items():
            files["question/" + key] = value
        info = dict(
            version="answer-scene/1",
            mode="evidence",
            model=self.about,
            trace=self.trace,
            answer=self.answer.record(),
            stop=self.answer.stop,
            complete=self.answer.complete,
            text=self.answer.text,
            notice=WARNING,
            files={k: digest(v) for k, v in files.items()},
        )
        return info, files

    def save(self, path):
        meta, assets = self.export()
        exchange.save(path, meta, assets)
        return meta


@torch.inference_mode()
def read(writer, edges, eye, prompt, page, about):
    """Call under the common model lock and active Ink adaptation."""
    if edges.reader is not writer or edges.mode != "distribution":
        raise ValueError("Use the writer and its learned edge distribution")
    original = photograph(page)
    query, appended = printed(prompt)
    sample = overview(original)
    req = region.request(writer.proc, sample, query)
    answer, features, hw = region.scan(writer.net, req, limit=32)
    raw = print_location.raw(edges.net, regional_evidence.prepare(features, hw), hw)
    atoms = print_location.edges(raw, hw)
    scene = field.inspect(eye.net, original)
    if tuple(scene.view) != sample.size:
        raise ArithmeticError("Inconsistent photo views")
    # Only anonymous visible writing crosses from the answer to the locator.
    strip = reading.opaque(answer.displayed.payload)
    seen, cue = field.observe(eye.net, scene, strip, "answer")
    log = location(scene.boxes, original.size, *atoms, eye.net.sites.device)
    chosen, control = select(scene, cue, log)
    glyph = Glyph.from_image(original.crop(tuple(chosen["box"])))
    trace = chosen | dict(
        map_only=control,
        changed=control["box"] != chosen["box"],
        source=ink.visual_hash(original),
        size=list(original.size),
        view=list(sample.size),
        glyph=glyph.digest,
        appended=appended,
        request=ink.visual_hash(query.picture()),
        first=digest(features.astype("<f2", copy=False).tobytes()),
        distribution=digest(raw.astype("<f4", copy=False).tobytes()),
        grid=list(hw),
        packet=digest(answer.displayed.payload),
        answer_strip=digest(seen.tobytes()),
        active=bool((seen < 238).any()),
        sites=len(scene.ids),
        word_model=edges.pin,
        optical_model=eye.pin,
    )
    return Return(prompt, query, original, answer, Folio((glyph,)), trace, about)
