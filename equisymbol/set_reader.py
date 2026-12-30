"""Answer a question with a variable number of quotations from a visual page.

No textual readback, knowledge of the source language, or requested count
is required for the decision. Items retain their original page cuts.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from safetensors.torch import load
from radial.stream_folio import Folio

from . import set_reading as law, turn_reader as live, window_system as ws
from .phrase_execution import layout

SPAN = ws.m.INTERVAL


class Run(ws.Run):
    """Produce all intensities. The old single best coordinate checks the replay."""

    def _read(self, field):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            r = self.scorer(field, self.bounds)
        rates = law.log_intensity(r.strength).exp()
        p = r.logits.double().softmax(dim=1)
        self.current = (p * rates[:, None]).reshape(-1, SPAN), rates
        score, index = p.flatten().max(0)
        return torch.stack((index.double(), score))

    @torch.inference_mode()
    def read(self, part, *args):
        self.bounds.copy_(torch.as_tensor([part.bounds], device=self.device))
        i, j, _, _ = self(*args)
        x, w = self.scores[layout(*self.last_layout)] if self.buffers else self.current
        q = args[-1]
        a, b = part.bounds
        cell = x[q + a : q + b].cpu().numpy().copy()
        if not a <= i < b or not j <= part.size or cell.shape != (b - a, SPAN):
            raise ArithmeticError("Unowned answer")
        if cell[i - a, j - i - 1] != cell.max():
            raise ArithmeticError("Stale replay address")
        if not math.isclose(
            float(cell.sum()), float(w), rel_tol=1.0e-12, abs_tol=1.0e-13
        ):
            raise ArithmeticError("Incomplete view")
        return cell


def identity(obs, n):
    original = obs.original
    if not obs.photographed:
        return [
            ws.visual_cache.identity(g)
            for g in original.stream(0, n, proposed=True).cells
        ]
    # Only equality of the actual proposed display glyphs is significant.
    # Register indices can alias. For a mark without an index retain all pixels.
    match = {}
    result = []
    for i, k in enumerate(original.choices):
        if k < 0 or int(k) not in match:
            key = ws.visual_cache.identity(
                original.stream(i, i + 1, proposed=True).cells[0]
            )
            if k >= 0:
                match[int(k)] = key
        else:
            key = match[int(k)]
        result.append(key)
    if len(result) != n:
        raise ArithmeticError("Incomplete visual field")
    return result


@dataclass(frozen=True)
class Response:
    items: tuple[live.Answer, ...]
    mode: law.Choice
    proposal: np.ndarray
    observation: ws.Page
    timings: dict
    page: int
    prompt: int

    @property
    def empty(self):
        return not self.items


class Reader:
    def __init__(self, engine):
        self.engine = engine

    @classmethod
    @torch.inference_mode()
    def restore(cls, weights, *, expected, joint, camera, device="cpu", graphs=False):
        # Populate the existing reader once. No ancestral attention graph is needed.
        engine = live.Reader.restore(
            device=device,
            graphs=False,
            root=Path(weights).parent,
            arm="joint",
            state=None,
            camera=camera,
            joint=joint,
            bank=[],
        )
        system = engine.system
        net = system.attention.scorer
        tensors = load(live.checked(Path(weights), expected))
        net.load_state_dict(tensors, strict=True)
        net.requires_grad_(False).eval()
        if not all(torch.isfinite(v).all() for v in net.parameters()):
            raise ValueError("Nonfinite weights")
        system.attention = Run(net, system.attention.lexicon, graphs)
        return cls(engine)

    def question(self, value):
        if live.photograph(value):
            view = live.Page(self.engine.system, value)
            if view.n > ws.m.QUESTION:
                raise ValueError("Question exceeds the visual limit")
            term = view.observe(self.engine.gap).original.stream(
                0, view.n, proposed=True
            )
        else:
            term = self.engine.system.model.prepare(value).working.visual.strip_labels()
        if not isinstance(term, Folio) or not 1 <= len(term) <= ws.m.QUESTION:
            raise ValueError("Expected a nonempty visual question of at most 256 marks")
        return term

    @torch.inference_mode()
    def ask(self, page, question):
        with self.engine.lock:
            t = perf_counter()
            q = self.question(question)
            field = live.Page(self.engine.system, page)
            obs = field.observe(q)
            n = field.n
            a = perf_counter()
            table = np.zeros((n, SPAN), dtype=np.float64)
            end = 0
            for part, raw in obs.fields():
                if part.first != end:
                    raise ArithmeticError("Missing or repeated start")
                end = part.stop
                rates = self.engine.system.attention.read(part, *raw)
                table[part.first : end] = rates * ((end - part.first) / n)
            if end != n:
                raise ArithmeticError("Missing tail of page")
            b = perf_counter()
            choice = law.choose(identity(obs, n), table)
            answer = tuple(
                live.quoted(obs, item.start, item.end, item.chance, None)
                for item in choice.pooled
            )
            e = perf_counter()
            timing = dict(eyes=a - t, ranking=b - a, mode=e - b, whole=e - t)
            return Response(answer, choice, table, obs, timing, n, len(q))
