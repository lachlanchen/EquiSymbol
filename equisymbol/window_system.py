"""Read long visual passages with a single empty alternative and original ink.

Text and incoming streams supply consecutive physical marks. Full image inputs
use the same field addresses with an optical posterior at every location.
Neither the score head nor the window planner receives a string.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from radial.stream_folio import Folio

from . import page_flow, paired_support, visual_cache
from . import quote_or_silence as base
from . import window_reader as m
from .phrase_execution import Execution, layout
from .reading_session import _Fixed, _frame_or_image
from .uncertain_page import Field, Reply
from .visual_runs import expected

DEFAULT = base.ROOT / ".local" / "stream-v1" / "reading-windows"
RELEASE = "release.json"


@dataclass(frozen=True)
class Result:
    """Return the original proposal even when a caller elects to inspect a veto.

    Production callers should use answer. A decline carries no quote there.
    """

    proposal: Reply
    score: float
    cutoff: float
    language: int
    view: int
    rows: tuple
    probability_empty: float | None

    @property
    def accepted(self):
        return self.score >= self.cutoff

    @property
    def answer(self):
        return self.proposal if self.accepted else None


@dataclass(frozen=True)
class Page:
    original: object
    question: Folio
    windows: tuple
    letters: np.ndarray
    matches: np.ndarray
    question_optics: torch.Tensor
    passage_optics: torch.Tensor
    keys: np.ndarray
    photographed: bool

    def fields(self):
        q = len(self.question)
        for part in self.windows:
            clip = slice(part.origin, part.end)
            scan = self.matches[:, clip]
            geometry = (page_flow.run_probabilities if self.photographed else expected)(
                self.letters, scan
            )
            marks = torch.cat((self.question_optics, self.passage_optics[clip]))
            keys = np.concatenate((self.keys[:q], self.keys[q:][clip]))
            yield part, (keys, marks, geometry, q)

    def quote(self, i, j, p):
        ink = self.original.stream(i, j)
        visual = self.original.stream(i, j, proposed=True)
        if len(ink) != len(visual) or len(ink) != j - i:
            raise ArithmeticError("The returned evidence is misaligned")
        return Reply(ink, visual, i, j, p, self.original)


@torch.inference_mode()
def observe(system, question, source):
    """A whole camera pass. Window-specific match channels are computed lazily."""
    q = system.model.prepare(question).working.visual
    if not 0 < len(q) <= m.QUESTION:
        raise ValueError("Use a shorter nonempty question")
    photo = isinstance(source, Image.Image) or (
        isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
    )
    view = _frame_or_image(source) if photo else source
    if not photo or isinstance(view, Folio):
        scene = system.language.prepare(view)
        paper = scene.working.visual
        plan = m.windows(len(paper), len(q))
        field = _Fixed(scene.original.visual.strip_labels(), paper.strip_labels())
        glyphs = q.cells + paper.cells
        states, _ = system.cache.lookup(system.language.writer.writer.camera, glyphs)
        states = states.to(system.device)
        types = {}
        codes = np.fromiter(
            (types.setdefault(visual_cache.identity(g), len(types)) for g in glyphs),
            np.int32,
            count=len(glyphs),
        )
        letters = codes[: len(q)]
        match = (letters[:, None] == codes[None, len(q) :]).astype("f4")
        keys = np.fromiter(map(system._key, glyphs), np.uint16, count=len(glyphs))
        return Page(
            field,
            q,
            plan,
            letters,
            match,
            states[: len(q)],
            states[len(q) :],
            keys,
            False,
        )

    im, plane, _ = page_flow.unpack(view)
    boxes, space, states = (
        system._located(plane) if plane is not None else system._centers(im)
    )
    plan = m.windows(len(boxes), len(q))
    labels, query, keep, head = system._question(q)
    raw, winner, _ = system._moments(
        states, torch.as_tensor(space, device=system.device), query, keep, True
    )
    choices = raw[1].astype("i4")
    confidence = raw[2].copy()
    confidence[space] = 1
    args = im, boxes, choices, confidence, system.register
    field = Field(*args) if plane is None else page_flow.GrayField(*args, plane)
    keys = np.concatenate(
        (
            np.fromiter(map(system._key, q.cells), np.uint16, count=len(q)),
            system.rank[choices],
        )
    )
    return Page(
        field,
        q,
        plan,
        labels,
        raw[3:],
        head,
        system.embeddings.index_select(0, winner),
        keys,
        True,
    )


class Run(Execution):
    """One CUDA graph per existing bucket, with a live ownership range."""

    def __init__(self, net, lexicon, capture):
        self.bounds = torch.tensor([[0, 1]], device=next(net.parameters()).device)
        self.scores = {}
        self.current = None
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Expected frozen decision network")
        self.scorer = net
        super().__init__(net.base, lexicon, capture=capture)

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.scores[t, p] = self.current
        return replay

    def _read(self, field):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            r = self.scorer(field, self.bounds)
        self.current = m.summarize(r).flatten()
        return torch.stack((self.current[0], self.current[1].exp()))

    @torch.inference_mode()
    def read(self, part, *args):
        self.bounds.copy_(torch.as_tensor([part.bounds], device=self.device))
        i, j, _, _ = super().__call__(*args)
        score = self.scores[layout(*self.last_layout)] if self.buffers else self.current
        values = tuple(score.tolist())
        if int(values[0]) != (i + args[-1]) * m.INTERVAL + (j - i - 1):
            raise ArithmeticError("Stale candidate address")
        return values


class Reader:
    """One caller at a time per instance. No page retained between reads."""

    def __init__(self, system, arm, cuts, sha):
        self.system = system
        self.arm = arm
        self.cuts = cuts
        self.pin = sha

    @classmethod
    def load(cls, root=DEFAULT, *, sha256, arm="joint", device="cpu", capture=False):
        if arm not in ("local", "joint"):
            raise ValueError("Unknown trained reader")
        root = Path(root)
        manifest = root / RELEASE
        if paired_support.sha(manifest) != sha256:
            raise ValueError("Wrong window reader")
        spec = json.loads(manifest.read_bytes())
        if (
            spec["format"] != "EquiSymbol/Windows/1"
            or spec["reader"] != base.READER
            or spec["maximum"] != m.PAGE
            or spec["question"] != m.QUESTION
        ):
            raise ValueError("Wrong visual front end or window dimensions")
        item = spec["arms"][arm]
        path = root / (arm + ".safetensors")
        if paired_support.sha(path) != item["state"]:
            raise ValueError("Wrong window weights")
        cuts = tuple(item["cuts"])
        if len(cuts) != 2 or not all(math.isfinite(y) for y in cuts):
            raise ValueError("Invalid visual calibration")
        system = base.System.load(base.DEEP, base.READER, device=device, capture=False)
        # Reuse the identical optical and lexical components in place.
        with torch.inference_mode():
            net = m.Reader(system.reader).to(system.device)
            net.load_state_dict(load_file(str(path)), strict=True)
            net.requires_grad_(False).eval()
            params = sum(t.numel() for t in net.parameters())
            if params != spec["parameters"]["trainable"]:
                raise ValueError("Reader size disagrees with the release")
            system.attention = Run(net, system.attention.lexicon, capture)
        return cls(system, arm, cuts, sha256)

    @classmethod
    def frozen(cls, *, sha256, device="cpu", capture=False):
        previous = paired_support.Reader.load(
            sha256=sha256, device=device, capture=capture
        )
        return cls(previous.model, "frozen", previous.cuts, sha256)

    @torch.inference_mode()
    def read(self, question, source):
        page = observe(self.system, question, source)
        return self.select(page)

    @torch.inference_mode()
    def select(self, page):
        decoder = self.system.attention
        if self.arm == "frozen":
            ranks = []
            rows = []
            for k, (part, inputs) in enumerate(page.fields()):
                i, j, prob, _ = decoder(*inputs)
                raw = decoder.take()["paired"]
                d = paired_support.release(raw, self.cuts)
                rows.append((part.origin + i, part.origin + j, prob, *raw))
                ranks.append((d["value"] - d["cutoff"], -k, d))
            _, neg, d = max(ranks)
            i, j, p = rows[-neg][:3]
            return Result(
                page.quote(i, j, p),
                d["value"],
                d["cutoff"],
                d["language"],
                -neg,
                tuple(rows),
                None,
            )
        rows = tuple(decoder.read(part, *inputs) for part, inputs in page.fields())
        result = m.combine(page.windows, len(page.question), rows)
        reply = page.quote(result.left, result.right, result.probability)
        return Result(
            reply,
            result.log_odds,
            self.cuts[result.language],
            result.language,
            result.view,
            rows,
            result.empty,
        )
