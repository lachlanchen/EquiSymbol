"""Choose one of two answer laws *before* computing their logits.

One photograph has one camera pass. The learned selector takes the page
and the current question as two anonymous, ordered glyph sequences. Only
the chosen reader attends over the intervals of the page. A session owns
its own history. A failed request erases all history.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import threading

import numpy as np
import torch

from . import context_weights as cw, turn_reader as t

DEFAULT = t.DEFAULT.parent / "conditional-reading"
MODEL = "reader.json"
CLASSES = ("joint", "motion")
UNKNOWN = 2


@dataclass(frozen=True)
class Read:
    step: t.Step
    evidence: float
    applied: float
    choice: cw.Choice
    route: str
    memory: bool
    decline: bool
    keys: bytes

    @property
    def output(self):
        return self.step.output


def origin(engine, question):
    if not t.photograph(question):
        q = engine.system.model.prepare(question).working.visual.strip_labels()
    else:
        scan = t.Page(engine.system, question)
        if scan.n > t.ws.m.QUESTION:
            raise ValueError("The question exceeds 256 marks")
        q = scan.observe(engine.gap).original.stream(0, scan.n, proposed=True)
    if not 1 <= len(q) <= t.ws.m.QUESTION:
        raise ValueError("Use a question with 1 to 256 marks")
    return q


def classes(array, n):
    if not 0 < n < len(array) or array.max() > cw.CLASSES or array.min() < 0:
        raise ValueError("Invalid glyph dictionary or empty input")
    row = torch.tensor(np.asarray(array, dtype=np.int64), dtype=torch.long)
    return row[n:].unsqueeze(0), row[:n].unsqueeze(0)


def score(net, array, n):
    a, b = classes(array, n)
    return float(net(a, b).item())


def _attend(reader, view):
    return tuple(
        reader.system.attention.read(part, *args) for part, *args in view.fields()
    )


class Sequence:
    def __init__(self, model, page):
        self.engine = model
        self.page = page
        self.reset()

    def reset(self):
        with self.engine.lock:
            self.choice = cw.Choice()
            self.prior = None
            self.last = None

    @torch.inference_mode()
    def ask(self, question, *, forced=None, displaced=None):
        with self.engine.lock:
            try:
                return self._answer(question, forced, displaced)
            except Exception:
                self.reset()
                raise

    def _answer(self, question, forced, displaced):
        if forced is not None and (forced not in CLASSES or displaced is not None):
            raise ValueError("Invalid diagnostic policy")
        engine = self.engine
        current = origin(engine.joint, question)
        query = current
        view = self.page.observe(query)
        raw = view.keys.astype("<u2", copy=False).tobytes()
        evidence = score(engine.selector, view.keys, len(current))
        applied = evidence if displaced is None else float(displaced)
        choice = self.choice.next(applied)
        route = forced or CLASSES[int(choice.motion)]
        motion = route == "motion"
        memory = motion and self.prior is not None
        if (
            motion
            and self.last is not None
            and len(self.last) + len(current) < t.ws.m.QUESTION
        ):
            query = t.Folio(self.last.cells + engine.motion.gap.cells + current.cells)
            view = self.page.observe(query)
        rows = _attend(engine.motion if motion else engine.joint, view)
        posterior = change = None
        if motion:
            action = t.decision(view.windows, rows, self.prior)
            if action.word is None:
                answer = t.quoted(
                    view,
                    action.left,
                    action.right,
                    action.probability,
                    action.bank_mass,
                )
            else:
                ink = engine.motion.words[action.word]
                answer = t.Answer(
                    ink,
                    ink,
                    action.word,
                    None,
                    None,
                    None,
                    action.probability,
                    action.bank_mass,
                )
            refuse = action.word == UNKNOWN
            posterior = action.location
            change = action.change
        else:
            action = t.ws.m.combine(view.windows, len(query), rows)
            answer = t.quoted(view, action.left, action.right, action.probability, None)
            refuse = action.log_odds < engine.limits[action.language]
        step = t.Step(
            answer,
            len(current),
            len(query),
            choice.seen,
            query is not current,
            posterior,
            change,
            rows,
            view,
        )
        self.choice, self.last = choice, current
        self.prior = posterior.copy() if posterior is not None else None
        return Read(step, evidence, applied, choice, route, memory, bool(refuse), raw)


class Reader:
    def __init__(self, joint, motion, selector, limits):
        self.lock = threading.RLock()
        self.selector = selector
        self.joint = joint
        self.motion = motion
        self.limits = tuple(limits)

    @classmethod
    @torch.inference_mode()
    def restore(
        cls,
        *,
        device="cpu",
        graphs=False,
        root=DEFAULT,
        condition,
        displacement,
        bank,
        joint,
        camera,
        full=None,
    ):
        if (full is None) == (displacement is None) or len(bank) != t.law.WORDS:
            raise ValueError("Expected one representation of the selected network")
        old = t.Reader.restore(
            arm="joint",
            state=None,
            camera=camera,
            joint=joint,
            bank=[],
            device=device,
            graphs=graphs,
            root=t.DEFAULT,
        )
        spec = json.loads(t.checked(t.ws.DEFAULT / t.ws.RELEASE, joint))
        if len(old.system.shapes) != cw.CLASSES:
            raise ValueError("Incompatible glyph vocabulary")
        field = copy.copy(old.system)
        field.reader = copy.deepcopy(old.system.reader)
        net = t.law.Network(field.reader).to(field.device)
        if displacement is None:
            state = t.load(t.checked(t.DEFAULT / "motion.safetensors", full))
        else:
            old_state = {
                k: v.cpu() for k, v in old.system.attention.scorer.state_dict().items()
            }
            delta = t.load(
                t.checked(Path(root) / "displacement.safetensors", displacement)
            )
            state = cw.decode(old_state, delta, net.state_dict())
        net.load_state_dict(state, strict=True)
        net.requires_grad_(False).eval()
        if not all(torch.isfinite(v).all() for v in net.parameters()):
            raise ValueError("Invalid motion endpoint")
        field.attention = t.Run(net, field.attention.lexicon, graphs)
        words = []
        for i, h in enumerate(bank):
            raw = t.checked(t.DEFAULT / "course" / f"bank-{i:02d}.eqg", h)
            strip = t.Carrier.receive(t.lexicon(), raw)
            if strip.corrections or not 1 <= len(strip.ink) <= t.BAND:
                raise ValueError("Damaged answer bank")
            words.append(strip.ink)
        model = cw.Condition()
        model.load_state_dict(
            t.load(t.checked(Path(root) / "condition.safetensors", condition)),
            strict=True,
        )
        model.requires_grad_(False).eval()
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("Invalid conditioning weights")
        return cls(
            old, t.Reader(field, "motion", words), model, spec["arms"]["joint"]["cuts"]
        )

    @classmethod
    def load(cls, *, sha256, root=DEFAULT, device="cpu", graphs=False):
        data = json.loads(t.checked(Path(root) / MODEL, sha256))
        if data["format"] != "EquiSymbol/ConditionalReader/1":
            raise ValueError("Unknown reader")
        return cls.restore(
            device=device, graphs=graphs, root=root, **data["parameters"]
        )

    @torch.inference_mode()
    def open(self, source, *, control="live"):
        if control != "live":
            raise ValueError("Expected live questions")
        with self.lock:
            return Sequence(self, t.Page(self.joint.system, source))
