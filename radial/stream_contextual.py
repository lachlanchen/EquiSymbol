"""A provisional modern reading for one unknown shape in a visual sentence.

The display always retains the original. The paired language scores apply to
the predicted character and up to four *visible* right neighbours. The next
token cue alone uses no right context. Neither branch sees reference metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import regex
import torch
from torch.nn import functional as F

from .glyph_pixels import ink_field
from .glyph_sign import center, H
from .stream_atlas import Keys
from .stream_codec import START
from .stream_folio import Folio
from .stream_tape import Tape

HAN = regex.compile(r"\p{Han}")
LEFT = 24
RIGHT = 4
VISION = 8
LEXICAL = 4


def ranking(values, n):
    if not torch.isfinite(values).all():
        raise ValueError("Invalid scores")
    return torch.argsort(values, descending=True, stable=True)[:n].tolist()


@dataclass(frozen=True)
class Factors:
    chars: tuple[str, ...]
    vision: tuple[float, ...]
    given_left: tuple[float, ...]
    given_right: tuple[float, ...]
    next_char: str

    def output(self, weights, *, edit=None):
        a, b = weights
        if not all(math.isfinite(c) and c >= 0 for c in weights):
            raise ValueError("Invalid calibration")
        d = torch.tensor([self.vision, self.given_left, self.given_right], dtype=torch.float64).T
        # The basis acts on the optical and two language features before the
        # maximum is taken. Hooks can inspect or change the actual field.
        cue = torch.tensor([[1.0, a, b]], dtype=torch.float64)
        keys = Keys(d)
        field, values = keys.predict(cue, edit=edit)
        return int(values[0].argmax()), field, values[0]


@dataclass(frozen=True)
class Reading:
    visual: Folio
    index: int
    factors: Factors
    weights: tuple[float, float]
    chosen: int
    field: torch.Tensor
    scores: torch.Tensor

    @property
    def character(self):
        return self.factors.chars[self.chosen]

    @property
    def proposed(self):
        s = self.visual.project()
        return s[: self.index] + self.character + s[self.index + 1 :]

    @property
    def alternatives(self):
        p = self.scores.softmax(0)
        return tuple((self.factors.chars[i], float(p[i])) for i in ranking(self.scores, len(p)))


class Context:
    """Attach the trained image encoder and the same causal decoder used for language."""

    def __init__(self, language, signs, letters, joint):
        if language.training or signs.training:
            raise ValueError("Use frozen parameters")
        self.language = language
        self.net = signs
        self.letters = tuple(letters)
        if len(self.letters) != len(set(self.letters)) or len(self.letters) != len(signs.prototype):
            raise ValueError("Unexpected visual alphabet")
        self.joint = joint
        self.words = joint.alphabet
        self.device = next(language.parameters()).device
        self.image_device = next(signs.parameters()).device
        self.han = [j for j, c in enumerate(self.letters) if HAN.fullmatch(c)]
        self.tokens = {i: self.words.encode(self.letters[i]) for i in self.han}
        self.single = [i for i in self.han if len(self.tokens[i]) == 1]
        self.vocab = [self.tokens[i][0] for i in self.single]
        if len(self.han) < VISION or len(self.single) < LEXICAL:
            raise ValueError("Insufficient trained character inventory")
        with torch.inference_mode():
            self.keys = self.language.dic().detach()

    @classmethod
    def attach(cls, model):
        if model.basis != "direct":
            raise ValueError("Attach to an unmodified floating point language model")
        sign = model.model.camera.reader.sign
        return cls(model.model.language, sign.encoder, sign.letters, model.joint)

    def capture(self, value):
        if isinstance(value, Tape):
            reading = self.joint.read(value)
        else:
            if isinstance(value, bytes):
                value = Folio.read(value)
            reading = self.joint.transfer(value)[0]
        if len(reading.objects) != 1:
            raise ValueError("Expect exactly one unencoded shape")
        i = reading.objects[0][0]
        return reading.cells, i

    def evidence(self, pic):
        spec = center(ink_field(pic.original()))
        if spec is None:
            raise ValueError("No foreground")
        image = torch.as_tensor(spec[0], device=self.image_device).reshape(1, 1, H, H)
        return self.net(image.float() / 255.0)[0].flatten().cpu().double()

    def _prefix(self, left):
        ids = (START, *self.words.encode(left))
        history = {}
        state = self.language.states(
            torch.tensor([ids], device=self.device), keys=self.keys, cache=history
        )
        scores = F.linear(state[:, -1], self.keys).float()[0]
        lexical = [self.single[i] for i in ranking(scores[self.vocab], LEXICAL)]
        return ids, history, scores, lexical

    def _terms(self, history, initial, targets, tail):
        n = len(targets)
        branch = {i: tuple(x.expand(n, -1, -1, -1) for x in row) for i, row in history.items()}
        width = max(map(len, targets)) + len(tail)
        tokens = torch.zeros((n, width), dtype=torch.int64, device=self.device)
        for i, word in enumerate(targets):
            line = (*word, *tail)
            tokens[i, : len(line)] = torch.tensor(line, device=self.device)
        values = initial.expand(n, -1)
        parts = []
        for j in range(width):
            probs = values.float().log_softmax(-1)
            parts.append(probs.gather(1, tokens[:, j : j + 1]))
            if j < width - 1:
                h = self.language.states(tokens[:, j : j + 1], keys=self.keys, cache=branch)
                values = F.linear(h[:, -1], self.keys)
        seq = torch.cat(parts, dim=1).cpu().double()
        heads = tuple(float(row[: len(w)].sum()) for row, w in zip(seq, targets, strict=True))
        suffix = tuple(
            float(row[len(w) : len(w) + len(tail)].sum()) for row, w in zip(seq, targets, strict=True)
        )
        return heads, suffix

    @torch.inference_mode()
    def factors(self, pic, left, right):
        if len(left) > LEFT or len(right) > RIGHT:
            raise ValueError("Use a local window")
        vis = self.evidence(pic)
        best = [self.han[i] for i in ranking(vis[self.han], VISION)]
        prefix, history, scores, lexical = self._prefix(left)
        ids = tuple(dict.fromkeys((*best, *lexical)))
        signs = tuple(self.letters[i] for i in ids)
        targets = [self.tokens[i] for i in ids]
        tail = self.words.encode(right)
        for sign, word in zip(signs, targets, strict=True):
            if tuple(self.words.encode(left + sign + right)) != (*prefix[1:], *word, *tail):
                raise ValueError("Ambiguous word boundary")
        first, rest = self._terms(history, scores, targets, tail)
        return Factors(signs, tuple(float(vis[i]) for i in ids), first, rest, self.letters[lexical[0]])

    @torch.inference_mode()
    def read(self, value, weights, *, edit=None):
        surface, i = self.capture(value)
        s = surface.project()
        left = s[max(0, i - LEFT) : i]
        right = s[i + 1 : i + 1 + RIGHT]
        factors = self.factors(surface.cells[i], left, right)
        chosen, field, scores = factors.output(weights, edit=edit)
        return Reading(surface, i, factors, tuple(weights), chosen, field, scores)
