"""A whole-scan reader with a directly editable stream of visual marks.

Images enter at their original resolution. Text, tokens and named or unnamed
glyphs enter the same stream after printing. No string from that stream is
needed to choose an answer. A transcription can be read from the output marks.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph
from . import scan_pixels as px, scan_vision as v, scan_plane as p, scan_reader as m
from .scan_intervals import Windows
from .context_reader import Reader


class Field(NamedTuple):
    keys: np.ndarray
    measures: np.ndarray

    def __len__(self):
        return len(self.keys)


@dataclass(frozen=True)
class Sheet:
    """An ordered view of the original marks, their positions and any interventions."""

    ink: np.ndarray | None
    words: v.Words | None
    page: p.Document | None
    supplied: tuple[Glyph, ...] = ()
    changes: tuple[tuple[int, Glyph], ...] = ()
    failure: str | None = None

    @classmethod
    def image(cls, ink, words):
        return cls(
            ink,
            words,
            p.document(words, ink.shape),
            failure="no_words" if not len(words.boxes) else None,
        )

    @classmethod
    def stream(cls, value):
        cells = tuple(p.picture_query(value))
        return cls(None, None, None, cells)

    @classmethod
    def codes(cls, packet, *, missing=None):
        """Decode the printed repertoire, requiring physical fallback for unnamed cells."""
        text = p.terminal(packet)
        atlas = p.atlas()
        cells = []
        for j, s in enumerate(text):
            if s == p.UNKNOWN:
                if not isinstance(missing, Folio) or len(missing) != len(text):
                    raise ValueError("Unassigned direction requires its original visual stream")
                cells.append(missing.cells[j].anonymous())
            else:
                cells.append(atlas[p.NAMES.index(s)])
        if not cells:
            raise ValueError("Empty stream")
        return cls(None, None, None, tuple(cells))

    def __len__(self):
        return len(self.page) if self.page is not None else len(self.supplied)

    def change(self, index, cell):
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < len(self)
            or not isinstance(cell, Glyph)
        ):
            raise ValueError("Specify a visible address and a pictured replacement")
        changes = dict(self.changes)
        changes[index] = cell.anonymous()
        return replace(self, changes=tuple(sorted(changes.items())))

    def field(self, table):
        if self.page is None:
            labels = table.query(self.supplied)
            geo = np.zeros((len(labels), p.DIM), np.int8)
        else:
            labels = self.page.keys
            geo = self.page.measures
        if self.changes:
            labels = labels.copy()
            geo = geo.copy()
            for j, glyph in self.changes:
                labels[j] = table.query([glyph])[0]
                geo[j, -1] = 0
        return Field(labels, geo)

    def slice(self, start, end):
        """Return a source-aligned passage before and after explicit visual edits."""
        if not 0 <= start < end <= len(self):
            raise ValueError("Outside the displayed stream")
        if self.page is not None:
            out = self.page.quote(self.ink, start, end)
        else:
            raw = Folio(self.supplied[start:end]).strip_labels()
            out = dict(original=raw, visual=raw, word=[-1] * (end - start), locations=None)
        changed = {j - start: g for j, g in self.changes if start <= j < end}
        if self.page is None or changed:
            view = out["visual"]
            proposed = Folio(tuple(changed.get(i, g) for i, g in enumerate(view.cells)))
            forced = [k for k in out.get("unknown", []) if k not in changed]
            codes = p.project(proposed.cells, unknown=forced)
            text = p.terminal(codes)
            out.update(
                visual=proposed,
                codes=codes,
                text=text,
                unknown=[k for k, c in enumerate(text) if c == p.UNKNOWN],
            )
        return dict(**out, changed=sorted(changed))

    def pieces(self, limit=256):
        """Stream a long page. No crop name or named character is needed."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1024:
            raise ValueError("Use one through 1024 cells per piece")
        for i in range(0, len(self), limit):
            yield self.slice(i, min(len(self), i + limit))


def size(module):
    return sum(x.numel() for x in module.parameters())


class ScanReader:
    """A shared optical register, trained page detector, word camera and interval model."""

    def __init__(self, network, eye, detector, camera, directions):
        parts = (network, eye, detector, camera)
        if (
            not isinstance(network, m.Spatial)
            or any(x.training for x in parts)
            or any(t.requires_grad for module in parts for t in module.parameters())
        ):
            raise ValueError("Supply one complete set of frozen networks")
        self.net = network
        self.context = Reader(network.base, eye, "shared", None)
        self.detector, self.camera = detector, camera
        self.device = self.context.device
        if (
            directions.shape != (94, 256)
            or directions.dtype != torch.float32
            or directions.requires_grad
            or not torch.isfinite(directions).all()
            or directions.device != self.device
            or any(next(x.parameters()).device != self.device for x in parts)
        ):
            raise ValueError("Inconsistent camera directions or device")
        self.directions = directions
        self.initial = p.Table().bank(self.context)
        if self.initial.shape != (97, 384):
            raise ValueError("Missing optical observations")

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu"):
        """Load the final local reader. No teacher, training corpus or OCR service."""
        from hashlib import sha256
        import json
        from pathlib import Path
        from safetensors.torch import load
        from radial.stream_unlabelled_reader import CAMERA_SHA, camera
        from .visual_features import Camera

        header = Path(manifest)
        content = header.read_bytes()
        if not checksum or sha256(content).hexdigest() != checksum:
            raise ValueError("Unknown scan release")
        spec = json.loads(content)
        if (
            spec.get("format") != "scan-reader/1"
            or spec["eye"] != CAMERA_SHA
            or spec["alphabet"] != p.signature(p.atlas())
            or spec["arm"] not in ("spatial", "flat")
        ):
            raise ValueError("Wrong release or typeface")

        def state(stem):
            name = stem + ".safetensors"
            raw = (header.parent / name).read_bytes()
            if sha256(raw).hexdigest() != spec["files"][name]:
                raise ValueError("Damaged file " + name)
            weights = load(raw)
            if not all(v.isfinite().all() for v in weights.values()):
                raise ValueError("Invalid weights in " + name)
            return weights

        def restore(network, stem):
            offered = state(stem)
            expected = network.state_dict()
            if offered.keys() != expected.keys() or any(
                value.dtype != expected[k].dtype or value.shape != expected[k].shape
                for k, value in offered.items()
            ):
                raise ValueError("Incomplete state")
            network.load_state_dict(offered, strict=True)
            return network.eval().requires_grad_(False).to(device)

        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            reader = restore(m.Spatial(m.ContextReader(), spec["arm"]), spec["arm"])
            locate = restore(v.Detector(), "locate")
            line = restore(Camera(), "read")
            eye = camera(device=device)
            directions = state("directions")
            if directions.keys() != {"ink"} or directions["ink"].dtype != torch.float32:
                raise ValueError("Unknown optical key")
            result = cls(reader, eye, locate, line, directions["ink"].to(device))
            if result.inventory() != spec["inventory"]:
                raise ValueError("Inconsistent model size")
            return result

    def inventory(self):
        parts = dict(
            context=size(self.net.base),
            eye=size(self.context.eye),
            detector=size(self.detector),
            camera=size(self.camera),
            geometry=size(self.net) - size(self.net.base),
        )
        if size(self.context.eye) + size(self.net.base) != self.net.base.size():
            raise ValueError("Missing eye")
        return dict(
            components=parts,
            parameters=sum(parts.values()),
            bytes_permanent=sum(
                t.numel() * t.element_size()
                for k in (self.net, self.context.eye, self.detector, self.camera)
                for t in k.state_dict().values()
            ),
            cached_directions=self.directions.numel() * self.directions.element_size(),
            cached_observations=self.initial.numel() * self.initial.element_size(),
            atlas_rgba=sum(len(c.rgba) for c in p.atlas()),
        )

    @torch.inference_mode()
    def scan(self, value):
        """Do all localization and alignment from an uncut encoded image or PIL page."""
        ink = px.picture(value)
        try:
            words = v.scan(self.detector, self.camera, self.directions, ink)
        except OverflowError:
            return Sheet(ink, None, None, failure="overflow")
        return Sheet.image(ink, words)

    def prepare(self, value):
        if isinstance(value, Sheet):
            return value
        if (
            isinstance(value, Image.Image)
            or isinstance(value, bytes)
            and not value.startswith((b"<", b"eqglyph\x01"))
        ):
            return self.scan(value)
        if isinstance(value, torch.Tensor):
            return Sheet.codes(value)
        return Sheet.stream(value)

    @torch.inference_mode()
    def ask(self, question, source, *, erased=False):
        """Choose a span, copy the committed marks, then read the optional spelling."""
        sheet = self.prepare(source)
        query = self.prepare(question)
        if sheet.failure or query.failure:
            return dict(status=sheet.failure or "unreadable_query", stop="missing", text="")
        if len(query) > 861:
            return dict(status="question_too_long", stop="missing", text="")
        Windows(len(query), len(sheet))
        table = p.Table()
        q = query.field(table).keys
        fields = sheet.field(table)
        bank = self.initial if len(table.photos) == p.MISSING else table.bank(self.context)
        log = m.infer(self.net, bank, q, fields, erased=erased)
        result = sheet.slice(log["start"], log["end"])
        return dict(status="ok", stop="interval", **log, **result)
