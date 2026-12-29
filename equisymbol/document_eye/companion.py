"""Let the optional local writer see the source and the question as two pictures.

Neither the compact reader's rough spelling nor its answer enters the prompt.
The small model can instead decide which RGB regions the writer will see.
The output layer is shared with ordinary visual language turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run
from . import glance as g, pages

REQUEST = "第一张图是资料，第二张图是问题。请根据资料回答，只输出简短的原文，不要解释。"
LIMIT = 96


@dataclass(frozen=True)
class Written:
    answer: object
    info: dict
    view: object

    def export(self):
        raw = Carrier.make(lexicon(), self.answer.raw)
        shown = self.answer.displayed
        image, rectangles = print_run.proof(shown.ink)
        data = {
            "decisions.eqg": raw.payload,
            "written.eqg": shown.payload,
            "written.png": png(image),
            "view.png": png(self.view),
        }
        from .runtime import verify

        verify(data["written.eqg"], data["written.png"], rectangles, shown.ink)
        info = dict(
            self.info,
            answer=self.answer.record(),
            rectangles=[list(x) for x in rectangles],
            files={k: pages.sha(b) for k, b in data.items()},
        )
        return info, data


def frame(page, boxes, membership):
    if membership is None:
        return page, None
    view = g.choose(page.size, boxes, membership)
    return view.render(page), view.record()


def compile_images(proc, picture, question, budget):
    from equisymbol.visual_dialogue import reading_field as field, prompt

    if budget not in (896, 2560):
        raise ValueError("Unsupported page budget")
    # Exactly the same sampling and instruction for every 896-position arm.
    sampled = field.plane(proc, picture, budget)
    request = field.plane(proc, question, 384)
    frames = (sampled, request)
    ids = prompt.script(
        proc.tokenizer, [None, None, REQUEST], [v.length for v in frames]
    )
    return prompt.Prompt(ids, frames), [list(field.shape(v)) for v in frames]


def write(app, page, question, *, boxes=(), membership=None, budget=896, arm="ink"):
    from equisymbol import reading_recipes
    from equisymbol.visual_dialogue import sightline

    if arm not in ("ink", "original"):
        raise ValueError("Unsupported writer")
    if membership is not None and budget != 896:
        raise ValueError("The guided view uses 896 positions")
    start = perf_counter()
    plane, crops = frame(page, boxes, membership)
    ready = perf_counter()
    with reading_recipes.writer(app, arm) as writer, writer.lock:
        target, grids = compile_images(writer.proc, plane, question, budget)
        device = writer.net.lm_head.weight.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        feed = perf_counter()
        answer = sightline.write(writer.net, target, LIMIT, None)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    done = perf_counter()
    sizes = [int(np.prod(shape)) for shape in grids]
    info = dict(
        writer=arm,
        limit=LIMIT,
        grids=grids,
        page_positions=sizes[0],
        question_positions=sizes[1],
        prompt_positions=len(target.ids),
        budget=budget,
        view=pages.identity(plane),
        question=pages.identity(question),
        bands=crops,
        seconds=dict(
            planning=ready - start,
            encode=feed - ready,
            respond=done - feed,
            total=done - start,
        ),
    )
    return Written(answer, info, plane)


def respond(language, reply, mode="guided"):
    """A fresh answer. Keep the original quote and the writer's output separate."""
    if mode not in ("whole", "wide", "guided"):
        raise ValueError("Choose guided, whole or wide")
    reply.source.validate()
    reply.question.validate()
    with language._lock:
        if language._writers is None:
            raise RuntimeError("Closed writer")
        return write(
            language._writers.app,
            reply.source.picture,
            reply.question.picture,
            boxes=reply.source.boxes,
            membership=reply.posterior[:, 0] if mode == "guided" else None,
            budget=2560 if mode == "wide" else 896,
        )
