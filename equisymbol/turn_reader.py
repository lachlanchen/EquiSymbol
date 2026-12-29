"""Bounded visual memory for a sequence of questions about one page.

The deployed state is a visual question, a page and a posterior over its
marks. No transcript, reference answer, string index, or future question
is needed to choose a reply. Coordinates refer to the user's original cuts.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import threading

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from . import turn_attention as law, window_system as ws, page_reflow
from .visible_reply import Carrier
from .phrase_execution import layout

BAND = law.INTERVAL
EXTRAS = 1 + law.WORDS + law.SLOTS
RESET = ("current", "joint")
DEFAULT = ws.base.ROOT / ".local/stream-v1/turn-memory"
MANIFEST = "reader.json"
ALLOWED = ("motion", "words", "current")


class Run(ws.Run):
    """Return per-start summaries, with the same graph layouts as Joint."""

    def _read(self, field):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            r = self.scorer(field, self.bounds)
        self.current = law.summary(r).flatten()
        flat = r.span.flatten(1)
        score, index = flat.max(1)
        return torch.stack((index.float(), (score - flat.logsumexp(1)).exp())).flatten()

    @torch.inference_mode()
    def read(self, part, *args):
        self.bounds.copy_(torch.as_tensor([part.bounds], device=self.device))
        i, j, _, _ = self(*args)
        payload = (
            self.scores[layout(*self.last_layout)] if self.buffers else self.current
        )
        q = args[-1]
        # Every returned probability and position is native to this call.
        a, b = part.bounds
        row = payload.cpu().numpy().copy()
        cells = row[EXTRAS:].reshape(-1, 4)
        if j - i != int(cells[q + i, 3]) + 1 or not np.isfinite(row).all():
            raise ArithmeticError("Invalid recurrence summary")
        used = cells[q + a : q + b]
        if len(used) != part.stop - part.first or not a <= i < b:
            raise ArithmeticError("Unowned address")
        return row[:EXTRAS], used


@dataclass(frozen=True)
class Candidate:
    # A positive length refers to an original interval. A word ID refers
    # to a frozen optical strip, mutually exclusive with a page address.
    left: int | None
    right: int | None
    word: int | None
    probability: float
    bank_mass: float
    location: np.ndarray
    change: np.ndarray
    log_partition: float


def softmax(x):
    y = np.exp(x - np.max(x))
    return y / y.sum()


def transition(previous, preference, owner):
    """Integrate each kernel in O(14 n), including the finite-page correction."""
    n = len(previous)
    if (
        n == 0
        or previous.shape != (n,)
        or not np.isfinite(previous).all()
        or previous.min() < 0
        or abs(previous.sum() - 1) > 1e-6
        or preference.shape[1] != law.SLOTS
        or owner.shape != (n,)
    ):
        raise ValueError("Previous attention is not a probability law on this page")
    cut = np.empty((n, law.SLOTS + 1), dtype=np.int32)
    cut[:, 0] = 0
    cut[:, -1] = n
    cut[:, 1:-1] = (np.arange(n)[:, None] + law.BREAKS).clip(0, n)
    prefix = np.empty(n + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(previous, dtype=np.float64, out=prefix[1:])
    mass = np.diff(prefix[cut], axis=1)
    weights = np.exp(preference)[owner]
    out = np.log((mass * weights).sum(1) * n / (np.diff(cut, axis=1) * weights).sum(1))
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite attention shift")
    return out


def decision(plan, rows, previous=None):
    """Pool bank actions across views and mix native start masses globally."""
    if not plan or len(rows) != len(plan):
        raise ValueError("Supply every owned interval")
    head, values = zip(*rows, strict=True)
    head = np.stack(head).astype(np.float64)
    data = np.concatenate(values, axis=0).astype(np.float64)
    n = plan[-1].stop
    widths = np.array([v.stop - v.first for v in plan])
    if (
        head.shape != (len(plan), EXTRAS)
        or data.shape != (n, 4)
        or widths.min() < 1
        or not np.isfinite(head).all()
        or not np.isfinite(data).all()
        or any(
            len(w) != v.stop - v.first or v.first != (plan[j - 1].stop if j else 0)
            for j, (v, w) in enumerate(zip(plan, values, strict=True))
        )
    ):
        raise ValueError("Invalid turn geometry")
    owner = np.repeat(np.arange(len(plan)), widths)
    log_prior = np.log(widths / n)
    end = 1 + law.WORDS
    joint = head[:, 0] + log_prior
    word = np.logaddexp.reduce(head[:, 1:end] + log_prior[:, None], axis=0)
    shift = (
        np.zeros(n) if previous is None else transition(previous, head[:, end:], owner)
    )
    start = joint[owner] + shift
    focus = softmax(data[:, 0])
    mass = start + data[:, 1]
    total = float(np.logaddexp.reduce(np.concatenate((mass, word))))
    candidates = np.concatenate((start + data[:, 2], word))
    best = int(candidates.argmax())
    log_prob = float(candidates[best] - total)
    if log_prob > 1e-5 or not math.isfinite(log_prob):
        raise ArithmeticError("Invalid log mass")
    share = min(1.0, float(np.exp(word - total).sum()))
    peak = math.exp(min(0.0, log_prob))
    if best < n:
        width = int(data[best, 3]) + 1
        j = best + width
        v = plan[owner[best]]
        if width - 1 != data[best, 3]:
            raise ArithmeticError("Invalid endpoint")
        v.address(best, j)
        keys = (best, j, None)
    else:
        keys = (None, None, best - n)
    return Candidate(*keys, peak, share, focus, shift, total)


def photograph(source):
    return isinstance(source, Image.Image) or (
        isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
    )


class Page:
    """Retain only the question-independent computation on one page."""

    def __init__(self, system, source):
        self.system = system
        is_photo = photograph(source)
        value = ws._frame_or_image(source) if is_photo else source
        self.photo = is_photo and not isinstance(value, Folio)
        self.extra = ()
        if self.photo:
            image, plane, _ = ws.page_flow.unpack(value)
            boxes, gaps, states = (
                system._located(plane) if plane is not None else system._centers(image)
            )
            self.n = len(boxes)
            self.data = (
                image,
                plane,
                boxes,
                torch.as_tensor(gaps, device=system.device),
                states,
            )
            self.extra = tuple(getattr(system, "extra", ()))
        else:
            prepared = system.language.prepare(value)
            bank = prepared.working.visual.strip_labels()
            self.n = len(bank)
            self.field = ws._Fixed(prepared.original.visual.strip_labels(), bank)
            self.codes = {
                ws.visual_cache.identity(g): i for i, g in enumerate(bank.cells)
            }
            self.paper = np.fromiter(
                (self.codes[ws.visual_cache.identity(g)] for g in bank.cells), np.int32
            )
            self.keys = np.fromiter(map(system._key, bank.cells), np.uint16)
            self.optics = system.cache.lookup(
                system.language.writer.writer.camera, bank.cells
            )[0].to(system.device)
        if not 1 <= self.n <= ws.m.PAGE:
            raise ValueError("Use a page with 1 to 4096 marks")

    def observe(self, q):
        system = self.system
        plan = ws.m.windows(self.n, len(q))
        keys = np.fromiter(map(system._key, q.cells), np.uint16)
        if self.photo:
            image, plane, boxes, gaps, states = self.data
            labels, query, keep, head = system._question(q)
            raw, winner, _ = system._moments(states, gaps, query, keep, True)
            choices = raw[1].astype("i4")
            confidence = raw[2].copy()
            args = (image, boxes, choices, confidence, system.register)
            field = (
                ws.Field(*args)
                if plane is None
                else ws.page_flow.GrayField(*args, plane)
            )
            return ws.Page(
                field,
                q,
                plan,
                labels,
                raw[3:],
                head,
                system.embeddings.index_select(0, winner),
                np.concatenate((keys, system.rank[choices])),
                True,
            )
        # Equality is physical. New shapes that agree with each other receive
        # the same temporary code this turn even when they are absent on paper.
        codes = {}

        def get(g):
            k = ws.visual_cache.identity(g)
            if k in self.codes:
                return self.codes[k]
            return codes.setdefault(k, self.n + len(codes))

        labels = np.fromiter(map(get, q.cells), np.int32)
        query = system.cache.lookup(system.language.writer.writer.camera, q.cells)[
            0
        ].to(system.device)
        return ws.Page(
            self.field,
            q,
            plan,
            labels,
            (labels[:, None] == self.paper[None, :]).astype("f4"),
            query,
            self.optics,
            np.concatenate((keys, self.keys)),
            False,
        )


@dataclass(frozen=True)
class Answer:
    source: Folio
    visible: Folio
    word: int | None
    left: int | None
    right: int | None
    boxes: list | None
    probability: float
    bank_mass: float | None

    def packets(self):
        """Serialize anonymous ink, then permit optional token and string readback."""
        surface = Carrier.make(lexicon(), self.visible)
        original = (
            surface
            if self.visible is self.source
            else Carrier.make(lexicon(), self.source)
        )
        if original.corrections or surface.corrections:
            raise ArithmeticError("Corrupt return")
        return original, surface


@dataclass(frozen=True)
class Step:
    output: Answer
    question: int
    combined: int
    turns: int
    previous: bool
    probability: np.ndarray | None
    shift: np.ndarray | None
    views: tuple
    observation: ws.Page


class Sequence:
    def __init__(self, engine, page, control):
        self.engine = engine
        self.page = page
        self.control = control
        self.reset()

    def reset(self):
        self.count = 0
        self.prior = None
        self.last = None

    @torch.inference_mode()
    def ask(self, question):
        with self.engine.lock:
            engine = self.engine
            if photograph(question):
                # Apply the same camera to both physical fields, including
                # previous turns. A single blank requests the generic
                # class readout and carries no question text.
                picture = Page(engine.system, question)
                if picture.n > ws.m.QUESTION:
                    raise ValueError("The question exceeds 256 marks")
                origin = picture.observe(engine.gap).original.stream(
                    0, picture.n, proposed=True
                )
            else:
                origin = engine.system.model.prepare(
                    question
                ).working.visual.strip_labels()
            if not 1 <= len(origin) <= ws.m.QUESTION:
                raise ValueError("Use a question with 1 to 256 marks")
            q = origin
            keep = self.control != "cleared" and engine.mode not in RESET
            if (
                keep
                and self.last is not None
                and len(origin) + len(self.last) < ws.m.QUESTION
            ):
                q = Folio(self.last.cells + engine.gap.cells + origin.cells)
            view = self.page.observe(q)
            rows = tuple(
                engine.system.attention.read(part, *x) for part, x in view.fields()
            )
            posterior = None
            change = None
            if engine.mode == "joint":
                best = ws.m.combine(view.windows, len(q), rows)
                answer = quoted(view, best.left, best.right, best.probability, None)
            else:
                state = (
                    self.prior
                    if engine.mode == "motion" and self.control in ("live", "reverse")
                    else None
                )
                if state is not None and self.control == "reverse":
                    state = state[::-1]
                result = decision(view.windows, rows, state)
                if result.word is None:
                    answer = quoted(
                        view,
                        result.left,
                        result.right,
                        result.probability,
                        result.bank_mass,
                    )
                else:
                    strip = engine.words[result.word]
                    answer = Answer(
                        strip,
                        strip,
                        result.word,
                        None,
                        None,
                        None,
                        result.probability,
                        result.bank_mass,
                    )
                posterior = result.location
                change = result.change
            # Commit only after all geometry and the selected interval have passed.
            self.last = origin if keep else None
            self.prior = (
                posterior.copy()
                if engine.mode == "motion" and posterior is not None
                else None
            )
            self.count += 1
            return Step(
                answer,
                len(origin),
                len(q),
                self.count,
                q is not origin,
                posterior,
                change,
                rows,
                view,
            )


def quoted(view, i, j, prob, share):
    result = view.quote(i, j, prob)
    return Answer(result.evidence, result.visual, None, i, j, result.boxes, prob, share)


def checked(path, expected):
    contents = Path(path).read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError("Incorrect asset " + Path(path).name)
    return contents


class Reader:
    """Create independent visual conversations. Calls on shared weights serialize."""

    def __init__(self, system, mode, words=()):
        self.system = system
        self.mode = mode
        if mode not in (*ALLOWED, "joint") or (
            mode != "joint" and len(words) != law.WORDS
        ):
            raise ValueError("Unknown network or incomplete answer bank")
        self.words = tuple(words)
        self.gap = system.model.prepare(" ").working.visual.strip_labels()
        self.lock = threading.RLock()

    @classmethod
    @torch.inference_mode()
    def restore(cls, *, device, graphs, root, arm, state, camera, joint, bank):
        if arm not in ("joint", *ALLOWED):
            raise ValueError("Unknown reading policy")
        root = Path(root)
        old = ws.Reader.load(
            sha256=joint, device=device, capture=graphs and arm == "joint"
        )
        # Preserve the measured optics, including the paper-only gap.
        field = page_reflow.adapt(
            old,
            camera=ws.DEFAULT.parent / "reading-reflow/region.safetensors",
            sha256=camera,
            spaces=True,
        ).system
        if arm == "joint":
            return cls(field, arm)
        net = law.Network(field.reader)
        w = load(checked(root / (arm + ".safetensors"), state))
        net.load_state_dict(w, strict=True)
        net.requires_grad_(False).eval().to(field.device)
        if not all(torch.isfinite(v).all() for v in net.parameters()):
            raise ValueError("Invalid learned parameters")
        field.attention = Run(net, field.attention.lexicon, graphs)
        words = []
        for i, k in enumerate(bank):
            raw = checked(root / "course" / f"bank-{i:02d}.eqg", k)
            strip = Carrier.receive(lexicon(), raw)
            if strip.corrections or not 1 <= len(strip.ink) <= BAND:
                raise ValueError("Damaged reply bank")
            words.append(strip.ink)
        return cls(field, arm, words)

    @classmethod
    def load(cls, *, sha256, root=DEFAULT, device="cpu", graphs=False):
        item = json.loads(checked(Path(root) / MANIFEST, sha256))
        if item["format"] != "EquiSymbol/TurnReader/1" or item["arm"] not in ALLOWED:
            raise ValueError("No authorized conversation model")
        return cls.restore(
            device=device, graphs=graphs, root=root, **item["weights"], arm=item["arm"]
        )

    @torch.inference_mode()
    def open(self, source, *, control="live"):
        if control != "live" and (
            self.mode != "motion" or control not in ("cleared", "neutral", "reverse")
        ):
            raise ValueError("Unknown history intervention")
        with self.lock:
            return Sequence(self, Page(self.system, source), control)
