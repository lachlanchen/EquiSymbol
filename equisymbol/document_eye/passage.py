"""Offer a complete, inspectable source quotation even for an uncertain proposal."""

import math
from time import perf_counter

import torch

from equisymbol import window_system as w
from equisymbol.alphabet_attention import Pictured

from . import notice

RELEASE = "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8"


def evidence(answer, prompt):
    """Locate the chosen interval on both the complete input and one local view."""
    reply = answer.proposal
    plan = w.m.windows(len(reply.field), len(prompt))
    if not 0 <= answer.view < len(plan) or len(plan) != len(answer.rows):
        raise ArithmeticError("Invalid number of reading windows")
    chosen = plan[answer.view]
    chosen.address(reply.left, reply.right)
    if (
        not all(map(math.isfinite, (answer.cutoff, answer.score)))
        or answer.accepted != (answer.score >= answer.cutoff)
        or answer.language not in (0, 1)
    ):
        raise ArithmeticError("Invalid score or cutoff")
    return dict(
        score=answer.score,
        cutoff=answer.cutoff,
        above=answer.accepted,
        group=answer.language,
        windows=len(plan),
        index=answer.view,
        context=[chosen.origin, chosen.end],
        starts=[chosen.first, chosen.stop],
    )


class Reader:
    """The model sees the same tensors for identical ink from any source."""

    def __init__(self, net):
        if net.arm != "joint":
            raise ValueError("Expected the whole-page model")
        self.net = net

    @classmethod
    def load(cls, *, pin, device="cpu"):
        return cls(
            w.Reader.load(
                sha256=pin, device=device, capture=torch.device(device).type == "cuda"
            )
        )

    @torch.inference_mode()
    def __call__(self, page, question):
        start = perf_counter()
        sf, p = notice.value(page, w.m.PAGE + 1)
        qf, q = notice.value(question, w.m.QUESTION + 1)
        query = self.net.system.model.prepare(q).working.visual
        setup = perf_counter()
        result = self.net.read(Pictured(query), p)
        decided = perf_counter()
        answer = notice.pack(
            result.proposal,
            dict(source=sf, question=qf),
            query,
            "passage",
            None,
            dict(reader=w.base.READER, release=self.net.pin, system="joint"),
            span=evidence(result, query),
        )
        answer.record["seconds"] = dict(
            prepare=setup - start, read=decided - setup, proof=perf_counter() - decided
        )
        return answer
