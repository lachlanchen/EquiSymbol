"""Protect the whole-image task when camera decisions differ from raw ink."""

import numpy as np
import torch
import pytest

from equisymbol.answer_prediction import AnswerPredictor, Reader
from equisymbol.answering import AnswerPipeline
from research.answer_transfer import grade, verify, sources
from research.answer_transfer.printer import Typesetter, Position


def test_overlapping_boxes_and_blank():
    shape = np.full((4, 8), 255, dtype=np.uint8)
    places = [Position(1, 2, shape, (4, 4)), Position(10, 1, np.empty((0, 0), np.uint8), (10, 4))]
    read = verify.ink_index((16, 8), places)
    for boxes, targets in [
        ([(1, 2, 4, 6)] * 2, []),
        ([(1, 2, 5, 6)], [0]),
        ([(4, 2, 11, 6)], [0, 1]),
        ([(9, 0, 12, 7)], [1]),
    ]:
        assert read(boxes) == verify.crop_coverage((16, 8), places, boxes) == targets


def test_physical_gaps_and_typed_gaps():
    visible = {5, 7}
    row = dict(failed=None, sites=[5, 7], view="image")
    assert grade.score(row, [(5, 8)], visible) == (True, False)
    assert grade.score(row | {"view": "glyph"}, [(5, 8)], visible) == (False, False)
    assert grade.score(row | {"failed": "width"}, [(5, 8)], visible) == (False, False)
    assert grade.score(row | {"sites": [5, 6, 7]}, [(5, 8)], visible) == (True, True)


def test_repeated_valid_answers():
    choices = [{"text": "well"}, {"text": "well"}, {"text": "none"}]
    assert sources.sites("well, well", choices) == [(0, 4), (6, 10)]


@pytest.mark.parametrize(
    "lang,s,q",
    [("en", "Water flows through the city. ", "Which city?"), ("zh", "在河岸有很多树林。", "哪里？")],
)
def test_visual_question_evidence(lang, s, q):
    # The fixture tests transport, never credits a randomly initialized model for correctness.
    torch.manual_seed(14)
    net = Reader(AnswerPredictor().eval().requires_grad_(False), arm="predict")
    layer = AnswerPipeline(net)
    im, words = Typesetter(lang).print(s * 5)
    assert len(words) == 5 * len(s)
    scene = layer.prepare(im)
    assert len(scene.original.doc.index) > 1
    for mode in ("aligned", "erased"):
        r = layer.read(q, scene, mode=mode)
        start = r.reply.origin[0]["position"]
        assert r.visual.cells == scene.working.cells[start : start + len(r.visual)]
        assert r.evidence.cells == scene.original.cells[start : start + len(r.visual)]
        assert r.evidence == r.evidence.strip_labels()
    with pytest.raises(ValueError):
        layer.read(q, scene, mode="name-only")
