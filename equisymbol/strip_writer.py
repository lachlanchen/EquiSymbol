"""Write ordered visual strips. Resolve optional names only after writing."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load
import torch

from radial.stream_folio import Folio, Glyph
from .context_reader import optical
from .glyph_composition import Composer, GROUP, LITERALS, STEPS, WINDOW, SAMPLES
from .visible_spans import Choice, Table

POSITIONS = 12288


def checked(filename, expected):
    blob = Path(filename).read_bytes()
    if not expected or sha256(blob).hexdigest() != expected:
        raise ValueError("Wrong weight or literal file")
    return blob


def palette(data):
    x = np.load(BytesIO(data), allow_pickle=False)
    if x.dtype != np.uint8 or x.shape != (LITERALS, 32, 32):
        raise ValueError("Expected a small strip palette")
    return tuple(Glyph.from_image(Image.fromarray(p)) for p in x)


def paper(joint, value):
    if isinstance(value, Folio):
        return value.strip_labels()
    if not isinstance(value, str):
        raise TypeError("Expected text or an original Folio")
    paint = joint.alphabet.spelling.cell
    return Folio(tuple(paint(c).anonymous() for c in value))


def prompt(joint, source, question):
    p = paper(joint, source)
    q = paper(joint, question)
    if not len(p) or not len(q):
        raise ValueError("Supply a visible document and a visible request")
    return Folio(p.cells + paper(joint, "\n\n").cells + q.cells)


def _integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


def output(source, literals, act):
    i, w = act.start, act.width
    if not _integer(i) or not _integer(w):
        raise ValueError("A copy needs an integer position and width")
    if act.kind == "stop" and i == -1 and w == 0:
        return ()
    if act.kind == "copy" and i >= 0 and w > 0 and i + w <= len(source):
        return source.cells[i : i + w]
    if act.kind == "literal" and w == 1 and 0 <= i < len(literals):
        return (literals[i],)
    raise ValueError("Output address outside the article")


def replay(source, literals, decisions):
    if len(source) > WINDOW or not len(source):
        if decisions:
            raise ValueError("An inadmissible input must be recorded before any action")
        return Folio(()), "input_limit"
    visible = []
    stop = "cap"
    if len(decisions) > STEPS:
        raise ValueError("Response above the action limit")
    for j, a in enumerate(decisions):
        if (
            not math.isfinite(a.mass)
            or not 0 < a.mass <= 1 + 1e-12
            or not _integer(a.alternatives)
            or a.alternatives < 1
        ):
            raise ValueError("Invalid decision mass or multiplicity")
        chunk = output(source, literals, a)
        if not chunk or len(visible) + a.width > WINDOW:
            if j != len(decisions) - 1:
                raise ValueError("Trailing actions")
            stop = "eos" if not chunk else "output_limit"
            break
        visible.extend(chunk)
    if stop == "cap" and len(decisions) != STEPS:
        raise ValueError("Unfinished action trace")
    return Folio(tuple(visible)).strip_labels(), stop


@dataclass(frozen=True)
class Response:
    ink: Folio
    stop: str
    actions: tuple[Choice, ...]

    def display(self, joint):
        names = [joint.known(g) for g in self.ink.cells]
        places = [i for i, v in enumerate(names) if v is None]
        return dict(
            raw="".join("\ufffc" if c is None else c for c in names),
            images=[self.ink.cells[i].digest for i in places],
            positions=places,
            valid=self.stop not in ("input_limit", "no_page"),
            stop=self.stop,
            hash=self.ink.fingerprint,
            cells=len(self.ink),
        )


def samples(width):
    return tuple((width - 1) * k // (SAMPLES - 1) for k in range(SAMPLES))


class Writer:
    """No tokenizer runs on a supplied Folio. A choice always returns actual marks."""

    def __init__(self, net, eye, literals):
        if net.training or eye.training:
            raise ValueError("Use frozen inference weights")
        self.net = net
        self.eye = eye
        self.literals = tuple(g.anonymous() for g in literals)
        if len(set(self.literals)) != LITERALS or len(self.literals) != LITERALS:
            raise ValueError("Require the original literal pictures")
        self.device = next(net.parameters()).device

    @classmethod
    def load(cls, *, weights, literals, eye, device="cpu"):
        state = load(checked(*weights))
        net = Composer()
        current = net.state_dict()
        if set(state) != set(current) or any(
            x.dtype != current[k].dtype or x.shape != current[k].shape or not torch.isfinite(x).all()
            for k, x in state.items()
        ):
            raise ValueError("Invalid strip model")
        net.load_state_dict(state)
        return cls(net.requires_grad_(False).eval().to(device), eye, palette(checked(*literals)))

    @classmethod
    def attach(cls, reader, *, weights, literals):
        # Reuse visual weights already charged to the document reader.
        return cls.load(
            weights=weights,
            literals=literals,
            eye=reader.language.writer.writer.camera,
            device=reader.device,
        )

    def observe(self, inputs, n):
        labels = {}
        ids = np.zeros((len(inputs), n), dtype=np.int32)
        for j, x in enumerate(inputs):
            ids[j, : len(x)] = [labels.setdefault(c, len(labels)) for c in x.cells]
        literals = [labels.setdefault(c, len(labels)) for c in self.literals]
        seen = optical(self.eye, list(labels))
        whole = torch.as_tensor(ids, dtype=torch.long)
        whole = seen[whole]
        lengths = torch.tensor([len(x) for x in inputs], device=self.device)
        return self.net.encode(whole.to(self.device), lengths), whole, seen[literals]

    @torch.inference_mode()
    def _generate(self, inputs, combine):
        if not inputs:
            return []
        n = GROUP * ((max(map(len, inputs)) + GROUP - 1) // GROUP)
        if n * len(inputs) > POSITIONS or not n or n > WINDOW:
            raise ValueError("Split the input pack")
        field, whole, literal = self.observe(inputs, n)
        b = len(inputs)
        lookup = [Table(x.cells, self.literals, group=combine) for x in inputs]
        samples_x = torch.zeros(b, STEPS, SAMPLES, 384)
        lengths = torch.zeros((b, STEPS), dtype=torch.long)
        sizes = [0] * b
        selected = [[] for _ in inputs]
        active = list(range(b))
        for k in range(STEPS):
            h = self.net.visible(samples_x[:, :k].to(self.device), lengths[:, :k].to(self.device))
            score = self.net.decode(field, h, last=True)
            vec = torch.cat((score.gate[:, 0], score.pointer[:, 0].flatten(1)), 1).cpu().numpy()
            continuing = []
            for i in active:
                src = inputs[i]
                g = vec[i, : 3 + LITERALS]
                ptr = vec[i, 3 + LITERALS :].reshape(3, -1)[:, : len(src)]
                act = lookup[i].choose(g, ptr, combine=combine)
                selected[i].append(act)
                sizes[i] += act.width
                if not act.width or sizes[i] > WINDOW:
                    continue
                lengths[i, k] = act.width
                if act.kind == "literal":
                    samples_x[i, k] = literal[act.start]
                else:
                    samples_x[i, k] = whole[i, [act.start + j for j in samples(act.width)]]
                continuing.append(i)
            active = continuing
            if not active:
                break
        return [
            Response(*replay(src, self.literals, decisions), tuple(decisions))
            for src, decisions in zip(inputs, selected, strict=True)
        ]

    def replies(self, inputs, *, combine=True):
        """Accept arbitrarily many folios and keep order and all failures."""
        group = []
        width = 0
        for item in inputs:
            if not isinstance(item, Folio):
                raise TypeError("Pass visual inputs, not identity numbers")
            take = GROUP * ((len(item) + GROUP - 1) // GROUP)
            if (
                not len(item)
                or len(item) > WINDOW
                or max(width, take) * (len(group) + 1) > POSITIONS
                or len(group) == 32
            ):
                yield from self._generate(group, combine)
                group = []
                width = 0
            if not len(item) or len(item) > WINDOW:
                yield Response(Folio(()), "input_limit", ())
                continue
            group.append(item.strip_labels())
            width = max(width, take)
        yield from self._generate(group, combine)

    def write(self, x, *, combine=True):
        return next(self.replies([x], combine=combine))

    def ask(self, joint, source, question):
        return self.write(prompt(joint, source, question))
