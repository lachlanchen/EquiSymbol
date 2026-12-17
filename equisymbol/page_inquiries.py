"""A page that retains the direction of each mark, before any question.

Opening costs one exhaustive normalization per shape. Each later question
selects only the matching coordinates. The immutable state stores neither
a dense distribution nor an old answer. The application owns a serial
CUDA workspace shared by all open pages.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import RLock

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio
from . import page_flow as flow, reading_session as session
from .context_reader import optical
from .field_system import _quotation
from .focused import Launcher, stage
from .phrase_system import Observed, System, LIMIT
from .phrases import Page, View
from .reading_program import capture
from .uncertain_page import Field
from .visual_cache import identity
from .visual_features import MIN_POSTERIOR


# 256 halfs + (max, normalizer, winner, proposed slot, confidence) + gap
PER_SLOT = 533


def _views(packet):
    if packet.dtype != torch.uint8 or packet.ndim != 1 or not packet.is_contiguous():
        raise ValueError("Expected contiguous byte state")
    m, r = divmod(len(packet), PER_SLOT)
    if r or not 0 < m <= LIMIT or m % 64:
        raise ValueError("Invalid mark count")
    key, norm, summary, gaps = packet.split([512 * m, 8 * m, 12 * m, m])
    return (
        key.view(torch.float16).reshape(m, 256),
        norm.view(torch.float32).reshape(2, m),
        summary.view(torch.float32).reshape(3, m),
        gaps.view(torch.bool),
    )


@dataclass(frozen=True)
class _Memory:
    packet: torch.Tensor
    slots: int


class _Question:
    """No alphabet-sized operation in the second stage."""

    def __init__(self, base, stage, lane, max_prompt):
        from .alphabet_tiles import ROWS, COLUMNS, _agreements, triton

        m, q = stage.m, max_prompt
        dev = base.device
        self.slots = torch.zeros(q, dtype=torch.int32, pin_memory=True)
        self.index = self.slots.numpy()
        self.probability = torch.empty((q + 3, m), dtype=torch.float32, pin_memory=True)
        self.values = self.probability.numpy()
        slots = torch.empty_like(self.slots, device=dev)
        scores = torch.empty_like(self.probability, device=dev)

        def match():
            slots.copy_(self.slots, non_blocking=True)
            indices = slots.long().clamp_min_(0)
            keep = slots >= 0
            _agreements[(triton.cdiv(m, ROWS), triton.cdiv(q, COLUMNS))](
                stage.key,
                base.keys,
                base.scale,
                indices,
                keep,
                stage.gap,
                stage.norm,
                stage.summary,
                scores,
                m,
                q,
                len(base.keys),
                ROWS,
                COLUMNS,
                num_warps=4,
                num_stages=1,
            )
            query = base.embeddings.index_select(0, indices)
            rows = base.embeddings.index_select(0, stage.summary[0].long())
            self.probability.copy_(scores, non_blocking=True)
            return slots, scores, query, rows

        self.graph, self.state = capture(lane, match)

    def evaluate(self, labels, count):
        q = len(labels)
        self.index.fill(-1)
        self.index[:q] = labels
        self.graph.replay()
        _, _, query, rows = self.state
        # Answers may outlive the next request.
        head = query[:q].clone()
        ink = rows[:count].clone()
        torch.cuda.current_stream(ink.device).synchronize()
        probabilities = self.values[3 : 3 + q, :count].copy()
        if not np.isfinite(probabilities).all():
            raise ArithmeticError("Nonfinite visual query")
        return head, ink, probabilities


class _Stage:
    def __init__(self, base, lane, m):
        from .focused_tiles import _blocks, _merge, STRIDE, parts, ROWS, COLUMNS, triton

        self.m = m
        n = len(base.keys)
        self.packet = torch.zeros(m * PER_SLOT, dtype=torch.uint8, device=base.device)
        self.key, self.norm, self.summary, self.gap = _views(self.packet)
        self.blanks = torch.zeros(m, dtype=torch.bool, pin_memory=True)
        self.blank_array = self.blanks.numpy()
        self.out = torch.empty((2, m), dtype=torch.float32, pin_memory=True)
        self.stats = self.out.numpy()
        groups = parts(n)
        temp = torch.empty((m, groups, STRIDE), device=base.device)
        which = torch.empty(m, dtype=torch.long, device=base.device)

        def camera():
            self.gap.copy_(self.blanks, non_blocking=True)
            _blocks[(groups, triton.cdiv(m, ROWS))](
                self.key,
                base.keys,
                base.scale,
                temp,
                m,
                n,
                groups,
                ROWS,
                COLUMNS,
                STRIDE,
                num_warps=4,
                num_stages=1,
            )
            _merge[(m,)](
                temp,
                base.space.slots,
                self.gap,
                which,
                self.summary,
                self.norm,
                m,
                n,
                groups,
                STRIDE,
                float(MIN_POSTERIOR),
                num_warps=4,
                num_stages=1,
            )
            self.out.copy_(self.summary[1:], non_blocking=True)
            return temp, which

        self.graph, self.buffers = capture(lane, camera)
        self.heads = {q: _Question(base, self, lane, q) for q in (64, 256)}

    def bytes(self):
        return (
            self.blanks.nbytes
            + self.out.nbytes
            + sum(q.slots.nbytes + q.probability.nbytes for q in self.heads.values())
        )

    def store(self, x, gaps):
        n = len(gaps)
        if x.shape != (n, 256) or x.dtype != torch.float16 or stage(n) != self.m:
            raise ValueError("Wrong optical direction layout")
        self.blank_array[:n] = gaps
        self.blank_array[n:] = True
        self.key[:n].copy_(x)
        self.key[n:].zero_()
        self.graph.replay()
        packet = self.packet.clone()
        torch.cuda.current_stream(x.device).synchronize()
        stats = self.stats[:, :n]
        if not np.isfinite(stats).all():
            raise ArithmeticError("Invalid optical memory")
        return _Memory(packet, self.m), stats[0].astype("i4"), stats[1].copy()


@dataclass(frozen=True)
class Inquiry(Page):
    """The original layer remains available when edited or copied."""

    engine: object

    def storage(self):
        field = self.native.field.base
        original = field.original
        ink = (
            field.plane.nbytes
            if hasattr(field, "plane")
            else original.width * original.height * len(original.getbands())
        )
        return dict(
            slot_bytes=PER_SLOT,
            positions=len(field),
            capacity=self.native.optical.slots,
            device_bytes=self.native.optical.packet.nbytes,
            original_bytes=ink,
            coordinates=field.boxes.nbytes,
            observations=field.confidence.nbytes + field.choices.nbytes,
            edits=sum(len(g.rgba) for _, g in self.native.field.changes),
        )

    @torch.inference_mode()
    def observe(self, question):
        with self.engine.lock, torch.cuda.device(self.model.device):
            reader = self.model
            scene = self.native.field
            q = reader.model.prepare(question).working.visual
            if not 1 <= len(q) < LIMIT or len(q) + len(self) > LIMIT:
                raise ValueError("Use a question and page fitting 960 marks")
            labels = np.fromiter(
                (reader.known.get(identity(g), -1) for g in q.cells), dtype="i4", count=len(q)
            )
            head, rows, probs = self.engine.recall(self.native.optical, len(self), labels)
            prompt = self.engine.slot_keys[labels.clip(min=0)]
            unknown = np.flatnonzero(labels < 0)
            if len(unknown):
                self.engine.routes["unknown"] += 1
                extra = optical(reader.language.writer.writer.camera, [q.cells[i] for i in unknown])
                head[torch.as_tensor(unknown, device=reader.device)] = extra.to(reader.device)
                prompt[unknown] = [reader._key(q.cells[i]) for i in unknown]
            keys = np.concatenate((prompt, reader.rank[scene.base.choices]))
            if scene.changes:
                rows, details = session._intervene(probs, rows, q, scene.changes, reader)
                for i, g in scene.changes:
                    keys[len(q) + i] = reader._key(g)
            else:
                details = flow.run_probabilities(labels, probs)
            return Observed(scene, q, head, rows, details, keys)

    @torch.inference_mode()
    def answer(self, question, *, erase=False):
        with self.engine.lock, torch.cuda.device(self.model.device):
            return self.observe(question).answer(self.engine.attention, erase=erase)

    def ask(self, question):
        return _quotation(self.answer(question))


class Engine:
    """One set of reusable kernels for any number of pages. One GPU owner."""

    @torch.inference_mode()
    def __init__(self, base):
        self.base = base
        self.lock = RLock()
        self.routes = Counter()
        self.device = base.device
        if base.device.type != "cuda":
            raise ValueError("The compiled path requires a CUDA reader")
        self.slot_keys = base.rank[base.space.slots.cpu().numpy()]
        with torch.cuda.device(base.device):
            root = torch.cuda.current_stream()
            lane = torch.cuda.Stream()
            lane.wait_stream(root)
            with torch.cuda.stream(lane):
                self.stages = {m: _Stage(base, lane, m) for m in range(64, LIMIT + 1, 64)}
                self.attention = Launcher(base.attention, lane)
            root.wait_stream(lane)
            lane.synchronize()
        self.host_bytes = sum(k.bytes() for k in self.stages.values()) + sum(
            w.pinned.nbytes + w.score.nbytes for w in self.attention.windows.values()
        )

    @classmethod
    def load(cls, manifest, checksum, device="cuda:0"):
        return cls(System.load(manifest, checksum, device=device, capture=False))

    def recall(self, state, count, labels):
        target = self.stages[state.slots]
        target.packet.copy_(state.packet)
        q = len(labels)
        if q <= 256:
            self.routes["question"] += 1
            return target.heads[64 if q <= 64 else 256].evaluate(labels, count)
        # An unusually long question still uses exactly the same stored direction.
        from .open_page import _look_cuda
        from types import SimpleNamespace

        self.routes["long"] += 1
        r = self.base
        key, norm, summary, gaps = _views(state.packet)
        refs = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        ask = refs.clamp_min(0)
        x = SimpleNamespace(keys=key, norm=norm, summary=summary, gaps=gaps)
        mass = _look_cuda(x, r.keys, r.scale, ask, refs >= 0)[:, :count]
        return (
            r.embeddings.index_select(0, ask),
            r.embeddings.index_select(0, summary[0, :count].long()),
            mass.cpu().numpy(),
        )

    @torch.inference_mode()
    def open(self, source):
        """Uncut images make a new page. Other modalities keep the original interface."""
        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        if not photo:
            return self.base.open(source)
        raw = session._frame_or_image(source)
        if isinstance(raw, Folio):
            return self.base.open(raw)
        with self.lock, torch.cuda.device(self.device):
            r = self.base
            im, plane, _ = flow.unpack(raw)
            boxes, gap, states = r._located(plane) if plane is not None else r._centers(im)
            n = len(boxes)
            if n >= LIMIT:
                self.routes["width"] += 1
                return r.open(source)
            x = r.eye.key(states).to(r.keys.dtype)
            state, choices, confidence = self.stages[stage(n)].store(x, gap)
            for a in boxes, choices, confidence:
                a.setflags(write=False)
            args = (im, boxes, choices, confidence, r.register)
            base = Field(*args) if plane is None else flow.GrayField(*args, plane)
            return Inquiry(r, "lines", None, View(session.Layer(base), state), self)
