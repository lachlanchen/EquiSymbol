"""Choose a visible alternative from a single page, returning the original marks.

No recognized text, option numbers, BERT word vectors or reference strings
enter inference. Each layout is a complete form with two or more choices.
"""

from dataclasses import dataclass

import torch
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.reading_edition import printed
from equisymbol.ink_span import camera
from . import network, optics


@dataclass(frozen=True)
class Selection:
    record: dict
    payload: bytes | None = None
    image: bytes | None = None


def outcome(page, scan, logits, work):
    """Choose by row number only on exact ties. Keep ink and box order."""
    n = len(scan.widths) - 2
    assert tuple(logits.shape) == (n,)
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite evidence")
    scores = logits.tolist()
    i = max(range(n), key=lambda k: scores[k])
    idx = i + 2
    picked = scan.cells[idx]
    paper = optics.boxes_image(page, picked)
    packet = Carrier.make(lexicon(), paper)
    image, layout = printed(packet)
    common = dict(
        stop="complete",
        choice=i,
        work=work,
        scores=scores,
        tie=scores.count(scores[i]) > 1,
        bands=scan.bands,
        widths=scan.widths,
        source_boxes=picked,
        answer_boxes=layout,
    )
    return Selection(common, packet.payload, image)


def failed(why):
    return Selection(dict(stop=str(why), choice=None, scores=[], tie=False, work=0))


class Reader:
    def __init__(self, model, mode="shared"):
        if mode not in ("full", "shared", "repeat"):
            raise ValueError("Unknown reader")
        self.model = model
        self.mode = mode

    @torch.inference_mode()
    def read(self, page, *, hide="none"):
        gray = camera.gray(page)
        try:
            observations = optics.read_scan(self.model.optical, gray)
        except optics.Unreadable as err:
            return failed(err)
        points = optics.project(
            self.model.optical, self.model.language, observations.vectors
        )
        plan = network.plan([observations.widths], self.mode)
        logits = network.score(self.model.language, points, plan, hide)[0].cpu()
        return outcome(gray, observations, logits, plan.work)
