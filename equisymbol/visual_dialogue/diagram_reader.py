"""Answer a four-way visual question by writing a mark and returning its glyph strip.

The parent, the vocabulary projection and the page embedding stay fixed
for the lifetime of a Reader. All measurements use the visible prompt.
"""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
import torch

from . import (
    diagram_coupling as d,
    diagram_three as three,
    picture_memory as memory,
    reading,
    surface,
)


def clock(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    return perf_counter()


def observe(code, scores):
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite first decision")
    legal = scores[list(code.indices)].tolist()
    mark, ink = code.choose(legal)
    raw = surface.Surface(code.root)
    free = raw.step(scores)
    head = raw.book.render(raw.path)
    return dict(
        utilities=legal,
        command=mark,
        command_ink=ink.fingerprint,
        raw=free,
        raw_ink=head.fingerprint,
        raw_legal=free in code.indices,
        boundary=raw.path[0].boundary,
        raw_ties=int(raw.path[0].ties),
        raw_score=float(scores[free]),
    )


def read(model, code, inputs, *, memory_bank=None):
    """Try independent endings on one fixed image. Record real positions."""
    if memory_bank is None and len(inputs) != 1:
        raise ValueError("Singleton comparison takes one prompt")
    if memory_bank is not None and memory_bank.model is not model:
        raise ValueError("Incompatible cache")
    start = clock(model)
    out = (
        memory.singleton(model, inputs[0])
        if memory_bank is None
        else memory_bank.read(inputs)
    )
    batch = out.logits.cpu().numpy()
    done = clock(model)
    observations = [observe(code, scores) for scores in batch]
    elapsed = perf_counter() - start
    return observations, dict(
        forward=done - start,
        wall=elapsed,
        positions=out.positions,
        suffix=out.lengths,
        visual=out.visual,
        reused=out.reused,
        decisions=len(batch),
    )


def reduce_scores(values, method):
    if method in ("printed", "typed") and len(values) == 1:
        return np.asarray(values[0], np.float64)
    if method == "crossed" and len(values) == 4:
        return d.shifted(values).mean(0)
    if method == "three" and len(values) == 3:
        return three.estimate(values)
    if method == "conventional" and len(values) == 4:
        return d.shifted(values, d.TOGETHER).mean(0)
    raise ValueError("Wrong number of measurements or unknown reading")


def decide(code, values, method):
    scores = reduce_scores(values, method)
    idx, marks = code.choose(scores)
    return idx, marks, scores.tolist()


@dataclass(frozen=True)
class Selection:
    index: int
    command: reading.Input
    answer: reading.Input
    scores: list
    observations: list
    costs: dict


class Reader:
    """Use one loaded model with any number of standard or anonymous choices."""

    def __init__(self, model, proc):
        self.model = model
        self.proc = proc
        self.code = d.Code(proc.tokenizer)

    def select(self, image, question, options, method="printed"):
        """Image is one PIL page. Each alternative may itself contain unknown ink."""
        start = clock(self.model)
        page = d.plane(self.proc, image)
        choices = d.Choices(question, options)
        layouts = {
            "printed": d.CROSSED[:1],
            "crossed": d.CROSSED,
            "conventional": d.TOGETHER,
            "three": d.CROSSED[:3],
        }
        if method == "typed":
            sheets = [d.lexical(question, options)]
        elif method in layouts:
            sheets = [choices.sheet(z) for z in layouts[method]]
        else:
            raise ValueError("Unknown measurement")
        inputs = [d.build(self.proc, page, sheet) for sheet in sheets]
        ready = clock(self.model)
        saved = memory.PictureMemory(self.model, inputs[0]) if len(inputs) > 1 else None
        prepared = clock(self.model)
        data, costs = read(self.model, self.code, inputs, memory_bank=saved)
        idx, marks, scores = decide(self.code, [r["utilities"] for r in data], method)
        payload = choices.answer(idx)
        command = reading.channel(marks)
        costs.update(
            prepare=ready - start,
            prefix=prepared - ready,
            total=clock(self.model) - start,
            page_states=saved.size if saved else 0,
            cache_bytes=saved.bytes if saved else 0,
        )
        return Selection(idx, command, payload, scores, data, costs)
