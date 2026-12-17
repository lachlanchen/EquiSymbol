"""One reusable page state, one visual field request, one original-color reply.

This reader does not transcribe the page. It can return a region for inspection
or let another visual module read that region as a glyph stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from radial.stream_folio import Folio
from . import form_queries as q, form_ink as ink, form_vision as vision


def tensor(patches, device):
    return torch.from_numpy(patches).unsqueeze(1).to(device=device, dtype=torch.float32) * (1 / 255.0)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def pixels(page):
    if isinstance(page, Folio):
        return ink.compose(page)
    if isinstance(page, Image.Image):
        return ink.picture(ink.png(page))
    return ink.picture(page)


@torch.inference_mode()
def proposals(detector, words, page, device):
    transform = vision.Square.for_size(*page.size)
    view = transform.plane(page)
    out = detector(tensor(view[None], device))
    regions = q.locate(out)
    coords = transform.to_page(regions.boxes[0].cpu().numpy())
    usable = vision.valid(coords)
    # Coordinates are converted once, before reading any name.
    score = regions.score.masked_fill(torch.from_numpy(~usable[None]).to(device), -1e4)
    parts = vision.patches(vision.single_channel(page), coords)
    visual = words(tensor(parts, device))
    return q.Regions(regions.boxes, score, regions.roles), visual[None], coords


def check(outputs):
    if not all(np.isfinite(x).all() for x in outputs):
        raise ArithmeticError("Non-finite field query")


@dataclass(frozen=True)
class Reply:
    original: Folio
    position: tuple[int, int, int, int] | None
    address: int | None
    mass: float
    paths: tuple[float, ...]
    key: int | None
    key_mass: float
    single: int | None
    right: int | None

    def as_dict(self):
        from dataclasses import fields

        return {k.name: getattr(self, k.name) for k in fields(self) if k.name != "original"}


class Page:
    def __init__(self, reader, frame, regions, visual, positions):
        self.reader = reader
        self.source = frame
        self.rectangles = positions
        self.usable = np.flatnonzero(vision.valid(positions))
        self.visual = visual
        self.regions = regions
        a, b, _, _ = reader.network.links(regions, visual)
        self.keys = a
        self.scores = b

    def cut(self, index):
        if index is None:
            return Folio(())
        return ink.quote(self.source, self.rectangles[index])

    @torch.inference_mode()
    def ask_many(self, requests, face="sans"):
        """Independently score each strip. None denotes the empty optical control."""
        if not requests:
            return []
        if len(requests) > 128:
            raise ValueError("Use up to 128 questions at once")
        if len(self.usable) < 2:
            return [Reply(Folio(()), None, None, 0.0, (), None, 0.0, None, None) for _ in requests]
        tiles = np.stack(
            [
                np.zeros((q.HEIGHT, q.WIDTH), np.uint8)
                if x is None
                else vision.query(ink.query(x, face))
                for x in requests
            ]
        )
        engine = self.reader
        embeddings = engine.network.words(tensor(tiles, engine.device))
        match = engine.network.words.strength() * (embeddings @ self.visual[0].T)
        first, link, marginal = q.address(match[None], self.keys, self.scores)
        key = first.argmax(-1)
        answer = marginal.argmax(-1)
        conditional = link[0].index_select(0, key[0]).argmax(1)
        # Conditional links are not replaced by the most likely path.
        choose = link[0].index_select(1, answer[0]).T
        paths = (first[0] + choose).exp()
        # The spatial comparison uses full-color source coordinates.
        valid = torch.from_numpy(self.usable).to(engine.device)
        primary_indices = torch.searchsorted(valid, key[0]).contiguous()
        geometry = q.Regions(
            torch.from_numpy(self.rectangles[self.usable]).float().to(engine.device)[None],
            self.regions.score.index_select(1, valid),
            self.regions.roles.index_select(1, valid),
        )
        right = valid[q.closest(geometry, primary_indices[None])[0]]
        confidence = first[0].amax(1).exp()
        probability = marginal[0].amax(1).exp()
        info = torch.stack([key[0], answer[0], conditional, right], dim=-1).cpu().tolist()
        scores = torch.stack((confidence, probability), dim=-1).cpu().numpy()
        terms = paths.cpu().numpy()
        check((scores, terms))
        if not np.allclose(terms.sum(1), scores[:, 1], rtol=2e-5, atol=1e-7):
            raise ArithmeticError("Incomplete sum over keys")
        results = []
        for (k, dest, top, near), (mass_k, mass), route in zip(info, scores, terms, strict=True):
            if not all(j in self.usable for j in (k, dest, top, near)):
                raise ArithmeticError("Empty region chosen")
            box = tuple(map(int, self.rectangles[dest]))
            results.append(
                Reply(
                    self.cut(dest),
                    box,
                    dest,
                    float(mass),
                    tuple(map(float, route)),
                    k,
                    float(mass_k),
                    top,
                    near,
                )
            )
        return results

    def ask(self, request, face="sans"):
        return self.ask_many([request], face)[0]


class Reader:
    def __init__(self, network, device="cpu"):
        self.device = torch.device(device)
        self.network = network.to(self.device).requires_grad_(False).eval()
        if network.inventory()["total"] != 1497869:
            raise ValueError("Unknown field model")

    @classmethod
    def load(cls, manifest, pin, device="cpu"):
        path = Path(manifest)
        if digest(path) != pin:
            raise ValueError("Check model identity")
        data = json.loads(path.read_bytes())
        model = q.Reader()
        for part, module in model.named_children():
            state = path.parent / (part + ".safetensors")
            if digest(state) != data["modules"][part]:
                raise ValueError("Module changed")
            module.load_state_dict(load_file(str(state)), strict=True)
        return cls(model, device)

    @torch.inference_mode()
    def open(self, page):
        image = pixels(page)
        return Page(
            self, image, *proposals(self.network.detector, self.network.words, image, self.device)
        )

    def read(self, request, source, face="sans"):
        return self.open(source).ask(request, face)
