"""A measured article feature available after the first, irreversible search."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from .stream_dispatch import ARMS, Choice, ROOT
from .stream_edition import portfolio, CAPTIONS
from .stream_shared_editor import SharedEditor, Selected

WIDTH = len(CAPTIONS) + 1
ARTIFACT = Path("evidence/stream-v1/excerpts/dispatch/shelf/fit.json")
RULE = "c670577d820a4e3fc44395f4f0d12f287ee4c88f0a648c9d88ec17eea78b9aec"
QUESTIONS = "87bd784316694a58f17513f9b60076c50354ceacc83d9deb2189860d6b08b75f"


def displayed(page):
    return len(portfolio(page)) if page is not None else None


class Art:
    """Column conditional likelihoods over display size given each kind of editor."""

    def __init__(self, counts):
        a = np.asarray(counts)
        if (
            a.shape != (WIDTH, len(ARMS))
            or a.dtype.kind not in "ui"
            or a.min() < 0
            or a.max() > 2**32 - 1
        ):
            raise ValueError("Expect seven rows of three small nonnegative counts")
        z = a.astype(np.float64) + 1.0
        self.likelihood = z / z.sum(axis=0, keepdims=True)
        self.likelihood.flags.writeable = False

    @classmethod
    def load(cls, pin, root=ROOT):
        raw = (Path(root) / ARTIFACT).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Use the authenticated update")
        info = json.loads(raw)
        if (
            info["rule"] != RULE
            or info["questions"] != QUESTIONS
            or tuple(info["routes"]) != ARMS
            or tuple(info["stages"]) != tuple(CAPTIONS)
            or info["bindings"]["radial/stream_article_signal.py"]
            != sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            raise ValueError("The feature is incompatible with this implementation")
        return cls(info["counts"])

    def update(self, prior: Choice, n):
        p = np.asarray(prior.probabilities, np.float64)
        if (
            p.shape != (len(ARMS),)
            or not np.isfinite(p).all()
            or p.min() < 0
            or abs(1.0 - p.sum()) > 1e-10
            or ARMS[int(p.argmax())] != prior.arm
        ):
            raise ValueError("Expected a normalized three-editor decision")
        if n is None:
            return prior
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n < WIDTH:
            raise ValueError("Invalid number of displayed drawings")
        revised = p * self.likelihood[n]
        revised /= revised.sum()
        return Choice(ARMS[int(revised.argmax())], tuple(map(float, revised)), prior.visual)


@dataclass(frozen=True)
class After(Selected):
    initial: Choice
    count: int | None

    def trace(self, full=False):
        return super().trace(full) | dict(lookup_route=self.initial.report(), drawing_count=self.count)


class Guided:
    """One question, one lookup and one answer, even when the editor changes."""

    arm = "guided"

    def __init__(self, shared, art):
        self.shared = shared
        self.agent = shared.agent
        self.art = art

    @classmethod
    def attach(cls, agent, card, pin, *, root=ROOT, **options):
        signal = Art.load(pin, root=root)
        shared = SharedEditor.attach(agent, card, QUESTIONS, root=root, **options)
        return cls(shared, signal)

    def answer(self, q, *, edit=None, notify=None):
        with self.agent.guard:
            initial, writer = self.shared.choose(q.query.folio)
            visit = writer.consult(q)
            n = displayed(visit.page)
            revised = self.art.update(initial, n)
            response = self.shared.members[revised.arm].write(q, visit, edit=edit, notify=notify)
            return After(
                self.arm, visit, response.answer, response.items, response.edited, revised, initial, n
            )
