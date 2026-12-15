"""Ask a cached page a full visual question. Return two linked original strips."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from safetensors.torch import load
import torch
from . import address, ink, point, relation
from .language import Input
from .paper import BookInput


@dataclass(frozen=True)
class Pair(address.Responses):
    """A tuple MAP. Per-address probabilities are marginals at the chosen addresses."""

    log_probability: float
    multiplier: float

    @property
    def answer(self):
        return self.first.answer

    @property
    def companion(self):
        return self.second.answer


class Results:
    """One scoring pass can be read with different grouping assumptions."""

    def __init__(self, field, tapes, scores):
        self.field = field
        self.tapes = tapes
        self.scores = scores

    @torch.inference_mode()
    def decode(self, *, together=True):
        law = relation.linked(self.scores, self.field.data.lines, join=together)
        pick = law.best()
        lp = law.log_prob(pick.positions)
        posterior = law.marginals()
        n = posterior.size(-1)
        raw = pick.positions.masked_fill(pick.positions == -2, n - 1)
        at = posterior.gather(-1, raw.unsqueeze(-1)).squeeze(-1)
        if not torch.isfinite(at).all() or not torch.isfinite(lp).all():
            raise ArithmeticError("Nonfinite visual response")
        values = at[0].tolist()
        absent = posterior[0, ..., -1].tolist()
        marks = pick.positions[0].tolist()
        joint = lp[0].tolist()
        factors = law.factor[0].tolist()
        page = self.field.tape
        out = []
        for i, query in enumerate(self.tapes):
            hits = [
                address.output(page, k, p, r)
                for k, p, r in zip(marks[i], values[i], absent[i], strict=True)
            ]
            out.append(Pair(page.fingerprint, query.visual.fingerprint, *hits, joint[i], factors[i]))
        return out


class Field:
    @torch.inference_mode()
    def __init__(self, reader, tape):
        self.reader = reader
        self.tape = tape
        x, lines = ink.ribbon(tape)
        self.device = next(reader.model.parameters()).device
        self.data = point.Field(self._tensor(x), self._tensor(lines))
        self.view = reader.model.field(self.data)

    def _tensor(self, x):
        return torch.as_tensor(x, device=self.device)[None]

    @property
    def batch(self):
        # Bound the cross-comparison even on long pages.
        return min(8, max(1, 32768 // len(self.tape)))

    @torch.inference_mode()
    def compare(self, questions):
        if not 1 <= len(questions) <= self.batch:
            raise ValueError("Use many() for a large batch")
        tapes, x, lengths = relation.pack(self.reader.keys, questions)
        query = point.Request(self._tensor(x), self._tensor(lengths))
        result = self.reader.model.read(self.view, self.data.lines, query)
        return Results(self, tapes, result.logits)

    def many(self, questions, *, together=True):
        parts = []
        answers = []
        for q in questions:
            parts.append(q)
            if len(parts) == self.batch:
                answers.extend(self.compare(parts).decode(together=together))
                parts = []
        if parts:
            answers.extend(self.compare(parts).decode(together=together))
        return answers

    def ask(self, question, *, together=True):
        return self.compare([question]).decode(together=together)[0]


class Reader:
    def __init__(self, model, *, layer=None, keys=None):
        self.model = model.eval()
        self.layer = layer if layer is not None else BookInput(press="trained")
        self.keys = keys if keys is not None else Input("trained")

    @classmethod
    def load(cls, file, pin, *, device="cpu", **options):
        with Path(file).open("rb") as f:
            raw = f.read(2**20 + 1)
        if len(raw) > 2**20 or sha256(raw).hexdigest() != pin:
            raise ValueError("Require an authenticated visual relation model")
        state = load(raw)
        m = relation.Relation()
        m.load_state_dict(state, strict=True)
        if any(not t.isfinite().all() for t in m.parameters()):
            raise ValueError("Nonfinite weights")
        return cls(m.to(device), **options)

    def page(self, *parts):
        return Field(self, self.layer.stream(*parts))

    def read(self, question, source, *, together=True):
        return self.page(source).ask(question, together=together)
