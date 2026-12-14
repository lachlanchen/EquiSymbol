"""Reuse frozen optical measurements across questions asked about the same book."""

from __future__ import annotations
from collections import OrderedDict

import torch
from .stream_folio import Folio, Glyph
from .stream_written_page import Page, View, Answer, visual, pen, sampling


class CameraCache:
    """Bounded, in-memory reuse of unnamed input pictures.

    Keep this object local to one trusted caller or a single document. Keys
    compare every original RGBA byte with geometry. The limit covers those
    bytes and measurement tensors. Entry overhead is bounded separately by
    the number of keys. Batched optical convolutions may round differently
    from separate calls, so expose both routes for independent replay.
    """

    def __init__(self, eye, *, capacity=64 << 20, maximum=8192):
        if eye.training or any(p.requires_grad for p in eye.parameters()):
            raise ValueError("Use a fixed optical encoder in evaluation mode")
        if not 1 <= maximum <= 65536 or not 1 <= capacity <= 512 << 20:
            raise ValueError("Choose a bounded optical cache")
        self.eye = eye
        self.limit = capacity
        self.maximum = maximum
        self.data = OrderedDict()
        self.payload = 0
        self.hits = self.misses = self.within = self.lookups = self.evicted = 0

    def info(self):
        return dict(
            items=len(self.data),
            payload=self.payload,
            lookups=self.lookups,
            hits=self.hits,
            measured=self.misses,
            within=self.within,
            evicted=self.evicted,
        )

    def clear(self):
        self.data.clear()
        self.payload = 0

    def store(self, g, v):
        cost = len(g.rgba) + v.numel() * v.element_size()
        if cost > self.limit:
            return
        while self.payload + cost > self.limit or len(self.data) >= self.maximum:
            h, u = self.data.popitem(last=False)
            self.payload -= len(h.rgba) + u.numel() * u.element_size()
            self.evicted += 1
        self.data[g] = v.clone()
        self.payload += cost

    @torch.inference_mode()
    def observe(self, pages, device):
        if (
            not pages
            or not all(isinstance(p, Page) for p in pages)
            or self.eye.training
            or any(p.requires_grad for p in self.eye.parameters())
        ):
            raise ValueError("Use visual pages and the same frozen camera")
        b = len(pages)
        width = ((max(len(p.positions) for p in pages) + 3) // 4) * 4
        if b * width > 131072:
            raise ValueError("Split visual batch")
        roles = torch.full((b, width), pen.SOURCE_PAD, dtype=torch.long)
        # Deduplicate in first-encounter order. The network receives no key or address.
        table = {}
        take = []
        for j, page in enumerate(pages):
            r = page.roles
            roles[j, : len(r)] = torch.tensor(r)
            for g in page.positions:
                if isinstance(g, Glyph):
                    take.append(table.setdefault(g, len(table)))
        new = []
        records = torch.zeros(len(table), pen.EYE)
        self.lookups += len(take)
        self.within += len(take) - len(table)
        for g, k in table.items():
            if g in self.data:
                self.data.move_to_end(g)
                records[k] = self.data[g]
                self.hits += 1
            else:
                new.append(g)
        self.misses += len(new)
        for j in range(0, len(new), 512):
            part = tuple(new[j : j + 512])
            obs = visual.optical(self.eye, Folio(part), set())
            obs[:, 128:] = (obs[:, 128:] * 255).round() / 255
            for g, v in zip(part, obs, strict=True):
                records[table[g]] = v
                self.store(g, v)
        x = torch.zeros((b, width, pen.EYE))
        if take:
            x[roles == pen.CELL] = records.index_select(0, torch.tensor(take, dtype=torch.long))
        return View(x.to(device), roles.to(device))

    @torch.inference_mode()
    def write_batch(self, writer, pages, **options):
        if writer.camera is not self.eye:
            raise ValueError("Measurements belong to a different eye")
        view = self.observe(pages, writer.device)
        runs = sampling.predict(writer.model, *view, **options)
        return [Answer.render(p, r) for p, r in zip(pages, runs, strict=True)]
