"""Read a visual page once. Retain its first three blocks, including unencoded signs.

The only input to opening is the physical page. Later questions restore their
own correspondences. A new layout, a change to the ink or an edit returns
a new memory. Old evidence, positions and completed replies remain valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from collections import Counter
import numpy as np
import torch

from radial.stream_folio import Folio
from . import page_flow
from .field_system import _quotation
from .page_first import Field, Memory, pool
from .page_first_system import System
from .phrase_execution import layout, BUCKETS
from .phrase_reader import D, LOCAL
from .phrase_runs import LIMIT


@dataclass(frozen=True)
class Stored:
    keys: np.ndarray
    words: np.ndarray
    marks: np.ndarray
    memory: Memory

    @property
    def bytes(self):
        return self.memory.h.nbytes + self.memory.visual.nbytes


def slots(lexicon, keys, question):
    """The run algorithm is side-local. Its other field here is discarded in full."""
    n = len(keys)
    if not 1 <= n < LIMIT:
        raise ValueError("Side must leave room for its partner")
    metadata = np.empty(n + 1, dtype=np.uint16)
    if question:
        metadata[:n] = keys
        metadata[-1] = lexicon.gap
        grouped = lexicon.group(metadata, [[n, 1]])
        cut = int(np.argmax(grouped.words[0] == 2)) + 1
        return grouped.words[0, :cut].copy(), grouped.owners[:n].copy()
    metadata[0] = lexicon.gap
    metadata[1:] = keys
    grouped = lexicon.group(metadata, [[1, n]])
    cut = int(np.argmax(grouped.words[0] == 2)) + 1
    words = grouped.words[0, cut : int(grouped.lengths[0])].copy()
    if words[0] != 2 or words[-1] != 2:
        raise ValueError("Unmarked passage")
    words[0] = 0
    return words, grouped.owners[1:] - cut


def observations(page):
    base = page.model
    surface = page.native.field
    if page.camera == "marks":
        tiles = page.slice(0, len(page))
        optics, _ = base.cache.lookup(base.language.writer.writer.camera, tiles.cells)
        keys = np.fromiter(map(base._key, tiles.cells), dtype=np.uint16, count=len(page))
        return keys, optics.to(base.device)
    keys = base.rank[surface.base.choices]
    if hasattr(page, "engine"):
        from .page_inquiries import _views

        _, _, summary, _ = _views(page.native.optical.packet)
        ink = base.embeddings.index_select(0, summary[0, : len(page)].long())
    else:
        ink = page.native.optical.mean
    if surface.changes:
        p = [i for i, _ in surface.changes]
        additions = Folio(tuple(x for _, x in surface.changes))
        ink = ink.clone()
        ink[p] = base._question(additions)[3].to(ink.dtype)
        for i, mark in surface.changes:
            keys[i] = base._key(mark)
    return keys, ink


def position(n):
    # No answer or word evidence enters these eight channels.
    layout = page_flow.run_probabilities(np.array([-1], dtype=np.int32), np.zeros((1, n), np.float32))[
        1:
    ]
    layout[:, 8:] = 0
    return layout


def side(net, field):
    owner, _, cells = net.features(field)
    n = field.words.shape[1]
    pos = torch.arange(n, device=owner.device)[None, :]
    z = net.encode(field.words, pool(owner, cells, n), pos, (field.words != 1)[:, None, None, :])
    return Memory(z, cells)


def response(logits):
    top = logits.argmax(1, keepdim=True)
    prob = (logits.gather(1, top) - logits.logsumexp(1, keepdim=True)).exp()
    return torch.cat((top.float(), prob), 1).flatten()


def endpoints(score, q, n, size):
    index, prob = score
    i, k = divmod(int(index), 96)
    if not q <= i < i + k + 1 <= n or not 0 < prob <= 1.00001:
        raise ArithmeticError("Invalid output interval")
    return i - q, i + k + 1 - q, float(prob), size


def typed(words, marks, pixels, info, sizes):
    def to(x):
        return torch.as_tensor(x, device=pixels.device, dtype=torch.long)[None]

    return Field(
        to(words), to(marks), pixels[None], torch.as_tensor(info, device=pixels.device)[None], to(sizes)
    )


def make_reference(net, words, marks, ink, features):
    f = typed(words, marks, ink, features, [0, len(marks)])
    return side(net, f)


def joined(arrays, state):
    w, m = arrays
    cut = len(w)
    words = np.concatenate((w, state.words))
    words[cut] = 2
    return words, np.concatenate((m, state.marks + cut))


def answer_reference(net, state, question, rows, layout, q):
    w, m = question
    prompt = typed(w, m, rows[:q], layout[:q], [q, 0])
    p = net.retain(*prompt[:4], question=True)
    words, marks = joined(question, state)
    f = typed(words, marks, rows, layout, [q, len(rows) - q])
    scores = net.read_memory(f, p, state.memory)
    return endpoints(response(scores).tolist(), q, len(rows), len(words))


@dataclass(frozen=True)
class Page:
    actor: object
    original: object
    stored: Stored | None

    def __len__(self):
        return len(self.original)

    @property
    def native(self):
        return self.original.native

    @property
    def model(self):
        return self.original.model

    def slice(self, start, end, *, original=False):
        return self.original.slice(start, end, original=original)

    def replace(self, index, glyph):
        return self.actor.retain(self.original.replace(index, glyph))

    def storage(self):
        if hasattr(self.original, "storage"):
            stats = self.original.storage()
        else:
            optical = self.original.native.optical
            count = sum(t.nbytes for t in vars(optical).values() if torch.is_tensor(t)) if optical else 0
            stats = dict(positions=len(self), device_bytes=count)
        memo = self.stored
        stats["language_bytes"] = memo.bytes if memo else 0
        stats["device_bytes"] += stats["language_bytes"]
        stats["indices"] = memo.keys.nbytes + memo.words.nbytes + memo.marks.nbytes if memo else 0
        return stats

    def __call__(self, keys, rows, details, q):
        state = self.stored
        net = self.actor.net
        if state is None or len(keys) != len(self) + q or not np.array_equal(keys[q:], state.keys):
            raise ValueError("Question does not match retained page")
        query = slots(self.actor.lexicon, keys[:q], True)
        n = len(query[0]) + len(state.words)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rows.is_cuda):
            if self.actor.program and len(query[0]) <= PROMPT and q <= PROMPT:
                self.actor.routes["recorded"] += 1
                return self.actor.program[layout(len(rows), n)].answer(state, query, rows, details, q)
            self.actor.routes["eager"] += 1
            return answer_reference(net, state, query, rows, details, q)

    @torch.inference_mode()
    def answer(self, question, *, erase=False):
        with self.actor.lock:
            observed = self.original.observe(question)
            return observed.answer(self, erase=erase)

    def ask(self, question):
        return _quotation(self.answer(question))


PROMPT = 128


def masked_query(net, field, cut):
    """Hide every passage cell, even when the fixed prompt box is mostly padding."""
    dev = field.words.device
    active = torch.arange(PROMPT, device=dev)[None] < field.sizes[:, :1]
    keep = torch.arange(PROMPT, device=dev)[None] < cut
    sub = Field(
        field.words[:, :PROMPT].masked_fill(~keep, 1),
        field.marks[:, :PROMPT].masked_fill(~active, 0),
        field.optics[:, :PROMPT],
        torch.nn.functional.pad(field.layout[:, :PROMPT, :8], (0, 10)),
        torch.stack((field.sizes[:, 0], field.sizes[:, 0] * 0), 1),
    )
    return side(net, sub), keep, active


def finish(net, field, retained, cut):
    query, keep, active = masked_query(net, field, cut)
    h = retained.h.clone()
    h[:, :PROMPT] = torch.where(keep[..., None], query.h, h[:, :PROMPT])
    x = retained.visual.clone()
    x[:, :PROMPT] = torch.where(active[..., None], query.visual, x[:, :PROMPT])
    owner, visible, cells = net.features(field)
    return net.decide(field, owner, visible, cells, h, x).scores


class Recorded:
    """Replay the independent store or the late join, retaining no answers across calls."""

    def __init__(self, net, device, lane, tokens, groups):
        from .reading_program import capture

        self.tokens, self.groups = tokens, groups
        self.device = device
        self.packet = torch.zeros(3 + groups + 19 * tokens, dtype=torch.float32, pin_memory=True)
        self.buffer = self.packet.numpy()
        self.out = torch.empty(2, dtype=torch.float32, pin_memory=True)
        self.result = self.out.numpy()
        self.size = self.packet.nbytes + self.out.nbytes
        data = torch.zeros_like(self.packet, device=device)
        self.pixels = torch.zeros((1, tokens, 384), device=device)
        self.retained = Memory(
            torch.zeros((1, groups, D), device=device), torch.zeros((1, tokens, LOCAL), device=device)
        )

        def sample():
            data.copy_(self.packet, non_blocking=True)
            counts, depth, words, owners, info = data.split((2, 1, groups, tokens, 18 * tokens))
            return Field(
                words.long()[None],
                owners.long()[None],
                self.pixels,
                info.view(1, tokens, 18),
                counts.long()[None],
            ), depth.long()[None]

        def store():
            batch, _ = sample()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory = side(net, batch)
            return memory

        def answer():
            f, cut = sample()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                best = response(finish(net, f, self.retained, cut))
            self.out.copy_(best, non_blocking=True)
            return best

        self.buffer[:3] = (0, tokens, 0)
        self.store_graph, self.page = capture(lane, store)
        self.buffer[:3] = (1, tokens - 1, 3)
        self.answer_graph, self.selected = capture(lane, answer)
        self._data = data

    def inputs(self, words, marks, pixels, layout, q, cut):
        n, k = len(marks), len(words)
        dst = self.buffer
        dst[:3] = (q, n - q, cut)
        dst[3 : 3 + k] = words
        dst[3 + k : 3 + self.groups].fill(1)
        p = 3 + self.groups
        dst[p : p + n] = marks
        dst[p + n : p + self.tokens].fill(0)
        coords = dst[p + self.tokens :].reshape(self.tokens, 18)
        coords[:n] = layout
        coords[n:].fill(0)
        self.pixels[0, :n].copy_(pixels)
        self.pixels[0, n:].zero_()

    def remember(self, words, marks, ink, features):
        self.inputs(words, marks, ink, features, 0, 0)
        self.store_graph.replay()
        h = self.page.h[:, : len(words)].clone()
        cells = self.page.visual[:, : len(marks)].clone()
        # One pinned packet is reused. Finish its host transfer before returning.
        torch.cuda.current_stream(self.device).synchronize()
        return Memory(h, cells)

    def answer(self, state, prompt, pixels, features, q):
        cut = len(prompt[0])
        words, marks = joined(prompt, state)
        n, k = len(marks), len(words)
        self.inputs(words, marks, pixels, features, q, cut)
        self.retained.h[:, cut:k].copy_(state.memory.h)
        self.retained.visual[:, q:n].copy_(state.memory.visual)
        self.retained.h[:, k:].zero_()
        self.retained.visual[:, n:].zero_()
        self.answer_graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        return endpoints(self.result.tolist(), q, n, k)


class Library:
    """One serial engine, any number of independently retained articles."""

    @torch.inference_mode()
    def __init__(self, system, *, capture=True):
        if (
            system.reader.joint
            or system.reader.training
            or any(p.requires_grad for p in system.reader.parameters())
        ):
            raise ValueError("Require a frozen reader with independent layers")
        self.base = system
        self.lexicon = system.attention.lexicon
        self.net = system.reader
        self.lock = RLock()
        self.routes = Counter()
        self.program = {}
        self.camera = system
        self.host_bytes = 0
        self.prepared_bytes = 0
        self.device = system.device
        if self.device.type == "cuda" and capture:
            from .page_inquiries import Engine
            from .line_packing import prepared

            self.camera = Engine(system)
            self.net = prepared(system.attention).net
            self.prepared_bytes = sum(
                p.nbytes
                for m in self.net.modules()
                if isinstance(m, torch.nn.Linear)
                for p in m.parameters(recurse=False)
            )
            with torch.cuda.device(self.device):
                main = torch.cuda.current_stream()
                lane = torch.cuda.Stream()
                lane.wait_stream(main)
                with torch.cuda.stream(lane):
                    self.program = {k: Recorded(self.net, self.device, lane, *k) for k in BUCKETS}
                main.wait_stream(lane)
                lane.synchronize()
            self.host_bytes = self.camera.host_bytes + sum(x.size for x in self.program.values())

    @classmethod
    def load(cls, manifest, checksum, *, device="cpu", capture=True):
        return cls(System.load(manifest, checksum, device=device), capture=capture)

    @torch.inference_mode()
    def retain(self, page):
        if page.model is not self.base:
            raise ValueError("Wrong visual reader")
        if not 1 <= len(page) < LIMIT:
            return Page(self, page, None)
        with self.lock, torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            keys, ink = observations(page)
            words, marks = slots(self.lexicon, keys, False)
            features = position(len(page))
            if self.program:
                cell = self.program[layout(len(page) + 1, len(words) + 3)]
                state = cell.remember(words, marks, ink, features)
            else:
                state = make_reference(self.net, words, marks, ink, features)
            for a in keys, words, marks:
                a.setflags(write=False)
            return Page(self, page, Stored(keys, words, marks, state))

    def open(self, source):
        with self.lock:
            return self.retain(self.camera.open(source))
