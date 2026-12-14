"""Segmented pictures to visible answers. No recognition model is loaded."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .stream_cursive import ARMS, Cursive, SEED
from .stream_scalar import join, modes
from .stream_selection_base import ROOT, asset
from .stream_thumbnail import Thumbnail
from . import stream_written_page as w

DOC = w.DOC / "reciprocal"
LOCAL = w.LOCAL.parent / "reciprocal"
DESIGN = "b00e29ec3b8135810b6a092dc5190ee80348bc374e66e265ff61660fc66ba16e"


def release(arm, pin, *, root=ROOT, file=None):
    if arm not in ARMS:
        raise ValueError("Unknown optical projection")
    root = Path(root).resolve()
    home = DOC / arm
    fit = json.loads(asset(root, home / "fit.json", pin).read_bytes())
    log = json.loads(asset(root, home / "schedule.json", fit["schedule"]).read_bytes())
    keep = fit["selected"]
    name = f"writer-{fit['steps']:06}.safetensors"
    if (
        not fit["steps"] > 0
        or log["design"] != DESIGN
        or keep["step"] != fit["steps"]
        or log["selection"]["updates"] != fit["steps"]
        or keep["file"] != name
        or log["arm"] != arm
        or fit["arm"] != arm
        or fit["batches"] != w.BATCHES
        or fit["initial_seed"] != SEED
        or fit["parameters"]["total"] != {"separate": 561595, "tied": 537019}[arm]
        or any(
            fit[k] != log[k]
            for k in ("batches", "sheet", "encoder", "parameters", "replay", "design", "initial_seed")
        )
    ):
        raise ValueError("Need the complete authenticated visual writer")
    return asset(root, LOCAL / arm / name if file is None else file, keep["weights"]), fit


class Window:
    """Local byte cache for thumbnails. Raw images always survive on the page."""

    def __init__(self, *, capacity=64 << 20, maximum=8192, compiled=None):
        if not (1 <= capacity <= 512 << 20 and 1 <= maximum <= 65536):
            raise ValueError("Require a bounded camera cache")
        self.prepare = Thumbnail(compiled=compiled)
        self.max = maximum
        self.limit = capacity
        self.cache = OrderedDict()
        self.payload = self.lookups = self.within = self.hits = self.misses = self.evicted = 0

    def info(self):
        return dict(
            items=len(self.cache),
            payload=self.payload,
            lookups=self.lookups,
            hits=self.hits,
            measured=self.misses,
            within=self.within,
            evicted=self.evicted,
        )

    def clear(self):
        self.cache.clear()
        self.payload = 0

    def images(self, cells):
        unique = {}
        take = [unique.setdefault(g, len(unique)) for g in cells]
        rows = torch.empty(len(unique), 256, dtype=torch.uint8)
        self.lookups += len(take)
        self.within += len(take) - len(unique)
        new = []
        for g, k in unique.items():
            if g in self.cache:
                rows[k] = self.cache[g]
                self.cache.move_to_end(g)
                self.hits += 1
            else:
                new.append(g)
        self.misses += len(new)
        for j in range(0, len(new), 512):
            group = new[j : j + 512]
            batch = torch.from_numpy(self.prepare(group))
            for g, v in zip(group, batch, strict=True):
                rows[unique[g]] = v
                cost = 256 + len(g.rgba)
                if cost > self.limit:
                    continue
                while len(self.cache) >= self.max or cost + self.payload > self.limit:
                    key, _ = self.cache.popitem(last=False)
                    self.payload -= 256 + len(key.rgba)
                    self.evicted += 1
                self.cache[g] = v.clone()
                self.payload += cost
        return rows.index_select(0, torch.tensor(take, dtype=torch.long))

    @torch.inference_mode()
    def observe(self, pages, device):
        if not pages or any(not isinstance(p, w.Page) for p in pages):
            raise ValueError("Expected visual pages")
        n = max(len(p.positions) for p in pages)
        n = ((n + 3) // 4) * 4
        b = len(pages)
        if b * n > 131072:
            raise ValueError("Split visual batch")
        roles = torch.full((b, n), w.pen.SOURCE_PAD, dtype=torch.long)
        for i, page in enumerate(pages):
            roles[i, : len(page.positions)] = torch.tensor(page.roles)
        raw = self.images(g for p in pages for g in p.positions if isinstance(g, w.Glyph))
        # Keep compatibility with the original sampler. Only 256 bytes are
        # measured per glyph. A private 128-channel margin remains zero.
        pixels = torch.zeros(b, n, w.pen.EYE)
        pixels[..., 128:][roles == w.pen.CELL] = raw.float() / 255
        return w.View(pixels.to(device), roles.to(device))

    @torch.inference_mode()
    def write_batch(self, writer, pages, **options):
        view = self.observe(pages, writer.device)
        events = w.sampling.predict(writer.model, *view, **options)
        return [w.Answer.render(p, r) for p, r in zip(pages, events, strict=True)]


def feedback(sensor, sequence, device):
    if not sequence:
        return None
    if len(sequence) >= 2048:
        raise ValueError("Excessive history")
    # Lifted cells use the same miniature rendering as input. Drawn cells
    # are already 16-pixel stamps and bypass all cropping.
    rows = []
    n = 0
    for turn in sequence:
        if isinstance(turn, w.Fragment):
            size = len(turn.cells)
            n += size
            if n > 4096:
                raise ValueError("Excessive output")
            raw = turn.tensor(None) if turn.stamps else sensor.images(turn.cells.strip_labels().cells)
            marks = torch.stack((raw[0].float(), raw.float().sum(0) / size, raw[-1].float())) / 255
            rows.append((marks, w.pen.INK, size))
        elif turn in (w.FIND, w.FIELD):
            rows.append((torch.zeros(3, 256), w.pen.LOOKUP if turn == w.FIND else w.pen.FIELD, 0))
        else:
            raise ValueError("Invalid history")
    x, y, z = zip(*rows)
    return w.pen.Canvas(
        torch.stack(x)[None].to(device),
        torch.tensor([y], device=device),
        torch.tensor([z], device=device),
    )


class Writer:
    def __init__(self, model, fit=None):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Use a frozen writer")
        self.model = model
        self.device = next(model.parameters()).device
        self.spec = fit

    @classmethod
    def load(cls, arm, pin, *, root=ROOT, file=None, device="cpu"):
        path, fit = release(arm, pin, root=root, file=file)
        m = Cursive(arm)
        m.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        if asdict(m.cfg) != fit["settings"] or m.sizes() != fit["parameters"]:
            raise ValueError("Changed architecture")
        return cls(m.requires_grad_(False).eval().to(device), fit)

    @torch.inference_mode()
    def write(self, page, *, prefix=(), sensor=None, **options):
        camera = Window() if sensor is None else sensor
        history = feedback(camera, prefix, self.device)
        return camera.write_batch(self, [page], prefix=history, **options)[0]

    @torch.inference_mode()
    def read(self, png):
        images = w.visual.read_sheet(png).to(self.device)
        indices, scores = modes(self.model.names(images.flatten(-2).float() / 255))
        if not torch.isfinite(scores).all():
            raise ArithmeticError("Nonfinite readout")
        return w.visual.TextView(
            tuple(map(join, indices.tolist())), tuple(scores.tolist()), sha256(png).hexdigest()
        )
