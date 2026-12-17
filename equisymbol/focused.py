"""One serial pass from an original page to a quoted glyph interval.

Retain all classes in the optical normalizer. Transfer the visual winner
and the agreement with each queried shape. There is no per-page memory in
this path. The interactive field, unknown-glyph input and pen are shared.
"""

from __future__ import annotations

from collections import Counter
import numpy as np
import torch
from PIL import Image

from . import page_flow as flow
from .phrase_execution import layout, BUCKETS, Field as Batch
from .phrase_system import LIMIT, System, Observed, optical
from .reading_program import capture
from .uncertain_page import Field
from .visual_features import MIN_POSTERIOR
from .visual_cache import identity

PROMPT = 128


def stage(n):
    if not 1 <= n < LIMIT:
        raise ValueError("Expected a nonempty page")
    return (n + 63) // 64 * 64


class Camera:
    """Fixed buffers for summary rows. Always transfer low-confidence sites too."""

    def __init__(self, reader, lane, width):
        from .focused_tiles import selected

        device = reader.device
        self.device = device
        self.x = torch.zeros((width, 256), dtype=torch.float16, device=device)
        self.metadata = torch.zeros((PROMPT + width,), dtype=torch.int32, pin_memory=True)
        self.index = self.metadata.numpy()
        codes = torch.empty_like(self.metadata, device=device)
        self.output = torch.empty((PROMPT + 3, width), dtype=torch.float32, pin_memory=True)
        self.view = self.output.numpy()

        def measure():
            codes.copy_(self.metadata, non_blocking=True)
            slots = codes[:PROMPT]
            query = slots.long().clamp_min_(0)
            out, winner = selected(
                self.x,
                reader.keys,
                reader.scale,
                reader.space.slots,
                codes[PROMPT:].bool(),
                query,
                slots >= 0,
                MIN_POSTERIOR,
            )
            page = reader.embeddings.index_select(0, winner)
            head = reader.embeddings.index_select(0, query)
            self.output.copy_(out, non_blocking=True)
            return codes, head, page, out

        self.graph, self.buffers = capture(lane, measure)

    def run(self, x, labels, gaps, extra):
        m, n = len(labels), len(gaps)
        if not 0 < m <= PROMPT or len(x) != n or stage(n) != len(self.x):
            raise ValueError("Incorrect measurement dimensions")
        self.index.fill(0)
        self.index[:m] = labels
        self.index[PROMPT : PROMPT + n] = gaps
        self.x[:n].copy_(x)
        self.x[n:].zero_()
        self.graph.replay()
        _, head, page, _ = self.buffers
        # Returned observations have their own buffers. Later questions
        # and graph replays cannot change earlier readings.
        h = head[:m].clone()
        f = page[:n].clone()
        if extra is not None:
            ids, v = extra
            h[ids] = v
        torch.cuda.current_stream(self.device).synchronize()
        data = self.view[: 3 + m, :n].copy()
        if not np.isfinite(data).all():
            raise ArithmeticError("Invalid optical probability")
        return data, h, f


class Window:
    def __init__(self, executor, lane, tokens, groups):
        device = executor.device
        self.device = device
        self.pinned = torch.zeros(2 + groups + 19 * tokens, dtype=torch.float32, pin_memory=True)
        self.indices = self.pinned.numpy()
        self.groups = groups
        self.size = tokens
        self.score = torch.empty(2, dtype=torch.float32, pin_memory=True)
        self.answer = self.score.numpy()
        self.pixels = torch.zeros((1, tokens, 384), device=device)
        inputs = torch.empty_like(self.pinned, device=device)

        def select():
            inputs.copy_(self.pinned, non_blocking=True)
            sizes, words, marks, desc = inputs.split((2, groups, tokens, 18 * tokens))
            sample = Batch(
                words.long()[None],
                marks.long()[None],
                self.pixels,
                desc.view(1, tokens, 18),
                sizes.long()[None],
            )
            result = executor._read(sample)
            self.score.copy_(result, non_blocking=True)
            return inputs, result

        # Valid positions and marks for a numerical warmup. No answer is kept.
        self.indices[:2] = 1, tokens - 1
        self.graph, self.buffers = capture(lane, select)

    def run(self, data, rows, features, q, total, active):
        t, n, m = self.indices, total, self.groups
        t[:2] = q, n - q
        t[2 : 2 + active] = data.words[0, :active]
        t[2 + active : 2 + m].fill(1)
        t[2 + m : 2 + m + n] = data.owners
        t[2 + m + n : 2 + m + self.size].fill(0)
        tail = t[2 + m + self.size :].reshape(-1, 18)
        tail[:n] = features
        tail[n:].fill(0)
        self.pixels[0, :n].copy_(rows)
        self.pixels[0, n:].zero_()
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        code, prob = self.answer.tolist()
        i, span = divmod(int(code), 96)
        if not q <= i < i + span + 1 <= n or not 0 < prob <= 1.00001:
            raise ArithmeticError("Invalid interval")
        return i - q, i + span + 1 - q, prob, active


class Launcher:
    def __init__(self, executor, lane):
        self.device = executor.device
        self.lexicon = executor.lexicon
        self.last_layout = None
        self.windows = {k: Window(executor, lane, *k) for k in BUCKETS}

    def __call__(self, keys, rows, details, q):
        n = len(keys)
        if (
            not 1 <= q < n <= LIMIT
            or rows.shape != (n, 384)
            or details.shape != (n, 18)
            or rows.device != self.device
        ):
            raise ValueError("Incomplete reading")
        grouped = self.lexicon.group(keys, [[q, n - q]])
        count = int(grouped.lengths[0])
        self.last_layout = n, count
        return self.windows[layout(n, count)].run(grouped, rows, details, q, n, count)


class Focus:
    """A serving plan for the same frozen visual language system."""

    @torch.inference_mode()
    def __init__(self, reader):
        self.base = reader
        self.language = reader.language
        self.model = reader.model
        self.device = reader.device
        if reader.device.type != "cuda":
            raise ValueError("Use the standard System for CPU execution")
        self.register = reader.register
        self.routes = Counter()
        self.slots = reader.rank[reader.space.slots.cpu().numpy()]
        with torch.cuda.device(reader.device):
            parent = torch.cuda.current_stream()
            lane = torch.cuda.Stream()
            lane.wait_stream(parent)
            with torch.cuda.stream(lane):
                self.optics = {i: Camera(reader, lane, i) for i in range(64, LIMIT + 1, 64)}
                self.attention = Launcher(reader.attention, lane)
            parent.wait_stream(lane)
            lane.synchronize()
        self.host_bytes = sum(x.metadata.nbytes + x.output.nbytes for x in self.optics.values()) + sum(
            x.pinned.nbytes + x.score.nbytes for x in self.attention.windows.values()
        )

    @classmethod
    def load(cls, manifest, checksum, device="cuda:0"):
        return cls(System.load(manifest, checksum, device=device, capture=False))

    def inventory(self):
        return self.base.inventory()

    def open(self, source):
        return self.base.open(source)

    @torch.inference_mode()
    def observe(self, question, source, *, controls=False):
        r = self.base
        q = r.model.prepare(question).working.visual
        k = len(q)
        if not 1 <= k <= PROMPT:
            self.routes["long_question"] += 1
            return r.observe(question, source, controls=controls)
        labels = np.fromiter((r.known.get(identity(g), -1) for g in q.cells), dtype="i4", count=k)
        im, plane, _ = flow.unpack(source)
        boxes, gap, states = r._located(plane) if plane is not None else r._centers(im)
        if k + len(boxes) > LIMIT:
            self.routes["width"] += 1
            return r.observe(question, source, controls=controls)
        x = r.eye.key(states).to(r.keys.dtype)
        extra = None
        ids = np.flatnonzero(labels < 0)
        qq = self.slots[labels.clip(min=0)]
        if len(ids):
            self.routes["unlisted"] += 1
            fresh = optical(r.language.writer.writer.camera, [q.cells[i] for i in ids])
            qq[ids] = [r._key(q.cells[i]) for i in ids]
            extra = torch.as_tensor(ids, device=r.device), fresh.to(r.device)
        else:
            self.routes["listed"] += 1
        stats, head, rows = self.optics[stage(len(boxes))].run(x, labels, gap, extra)
        selected = stats[1].astype("i4")
        confidence = stats[2].copy()
        confidence[gap] = 1
        inputs = (im, boxes, selected, confidence, r.register)
        field = Field(*inputs) if plane is None else flow.GrayField(*inputs, plane)
        structure = flow.run_probabilities(labels, stats[3:])
        key = np.concatenate((qq, r.rank[field.choices]))
        return Observed(field, q, head, rows, structure, key)

    def read(self, question, source, *, erase=False):
        from .reading_session import _frame_or_image
        from radial.stream_folio import Folio

        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        if photo:
            raw = _frame_or_image(source)
            if not isinstance(raw, Folio):
                return self.observe(question, raw).answer(self.attention, erase=erase)
        return self.base.read(question, source, erase=erase)
