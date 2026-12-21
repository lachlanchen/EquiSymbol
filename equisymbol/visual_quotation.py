"""Set the refusal threshold from the physical question, then deliver a strip of ink.

One request at a time. Page measurements, answers and questions are never
memoized. Typed marks use the same printing press as the original model.
"""

from __future__ import annotations
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio
from . import visual_calibration as v
from .page_flow import MAX_CELLS, GrayField, Field, run_probabilities, unpack
from .phrase_system import Observed
from .quote_or_silence import Reader as Earlier, Verdict
from .reading_session import _frame_or_image
from .visual_cache import identity


def compare(group, scores, cuts):
    decisions = v.indicators(group, scores, cuts)
    decisions["common_hit"] = v.allow(scores["separated"], cuts["common_hit"])
    return decisions


@dataclass(frozen=True)
class Result:
    group: int
    scores: dict
    choices: dict
    verdict: Verdict

    @property
    def answer(self):
        return self.verdict.answer


def decide(view, attention, group, cuts):
    proposal = view.answer(attention)
    values = attention.take()
    scores = {
        "separated": values["reader"],
        "separated_presence": values["reader_presence"],
        "confidence": proposal.probability,
    }
    decisions = compare(group, scores, cuts)
    level = v.combine(scores["separated_presence"], proposal.probability)
    verdict = Verdict(proposal, decisions["primary"], level, cuts["product"][group])
    return Result(group, scores, decisions, verdict)


class Reader:
    def __init__(self, model, rule, *, stream=True):
        if list(model.attention.heads) != ["reader"] or not model.sparse:
            raise ValueError(
                "Require the single decision branch and the sparse agreement calculation"
            )
        self.net = copy(model)
        self.rule = rule
        self.compact = stream and model.device.type == "cuda"
        if self.compact:
            from .quotation_tiles import contract

            self.net.contraction = contract
        # All keys in this index come from the permanent alphabet. Unseen
        # pictures receive their own measured key at inference.
        self.index = {identity(g): v.key(g) for g in model.register}

    @classmethod
    def load(
        cls, manifest, expected, original, *, device="cpu", capture=False, stream=True
    ):
        rule = v.Filter.load(manifest, expected)
        pin = json.loads(Path(manifest).read_bytes())["bindings"]["calibration"]
        earlier = Earlier.load(original, pin, device=device, capture=capture)
        return cls(earlier.model, rule, stream=stream)

    def question(self, marks):
        words = [
            self.index[k] if (k := identity(g)) in self.index else v.key(g)
            for g in marks.cells
        ]
        ids = np.fromiter(
            (self.net.shapes.get(key, 0) for key in words),
            dtype=np.uint16,
            count=len(words),
        )
        return v.group(self.rule.density, words), ids

    @torch.inference_mode()
    def observe(self, question, source):
        """Read the whole photo. Keep the evidence even for a rejected width."""
        m = self.net
        q = m.model.prepare(question).working.visual
        if not 1 <= len(q) < MAX_CELLS:
            raise ValueError("Question outside the available window")
        im, plane, _ = unpack(source)
        boxes, gap, states = m._located(plane) if plane is not None else m._centers(im)
        ok = len(q) + len(boxes) <= MAX_CELLS
        labels, query, keep, head = m._question(q)
        transfer, winner, _ = m._moments(
            states, torch.as_tensor(gap, device=m.device), query, keep, ok
        )
        chosen = transfer[1].astype("i4")
        confidence = transfer[2].copy()
        confidence[gap] = 1
        fields = (im, boxes, chosen, confidence, m.register)
        field = Field(*fields) if plane is None else GrayField(*fields, plane)
        group, ids = self.question(q)
        if not ok:
            return Observed(field, q, None, None, None, None), group
        seen = m.embeddings.index_select(0, winner)
        structure = run_probabilities(labels, transfer[3:])
        keys = np.concatenate((ids, m.rank[chosen]))
        return Observed(field, q, head, seen, structure, keys), group

    @torch.inference_mode()
    def read(self, question, source):
        """Photos, packets, native tokens and text share the decision and the writer."""
        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        value = _frame_or_image(source) if photo else source
        if photo and not isinstance(value, Folio):
            view, group = self.observe(question, value)
        else:
            view = self.net.separated(question, value)
            group = self.rule.assign(view.question)
        return decide(view, self.net.attention, group, self.rule.cuts)
