"""Use photographed glyphs, empty labels and a rotated-question control."""

from math import isclose
from types import SimpleNamespace
import numpy as np
from PIL import Image

from equisymbol.marked_support import select
from research.answer_transfer.printer import Position
from research.marked_evidence import project, grade, seal, study
from research.visual_reading.reserve import Print


def test_cover():
    v = np.array([[130, 100], [100, 70]], np.uint8)
    sites = [
        Position(1, 1, v, (1, 1)),
        Position(5, 1, np.zeros((0, 0)), (5, 3)),
        Position(10, 1, v, (10, 1)),
    ]
    screen = project.Surface(Image.new("L", (19, 7), 255), sites)
    assert screen.addresses(
        np.array([[1, 1, 2, 3], [4, 3, 6, 4], [11, 1, 12, 3]]), True
    ) == [0, 1]
    assert screen.addresses(np.array([[11, 2, 12, 3], [10, 1, 11, 2]]), True) == [2]
    assert screen.addresses(np.array([[4, 1, 5, 4]]), True) == []
    assert not screen.page.any()


def test_fresh_rendering():
    text = (
        "Compare the question about the deadline with the one about the location. " * 8
    )
    photo, sites = Print("en").print(text)
    screen = project.Surface(photo, sites)
    boxes = []
    for i, c in enumerate(sites):
        if 20 <= i < 155:
            u, v = c.center
            if c.visible:
                h, w = c.ink.shape
                boxes.append([c.x, c.y, c.x + w, c.y + h])
            else:
                boxes.append([u, v, u + 1, v + 1])
    matched = screen.addresses(np.asarray(boxes), True)
    assert set(range(20, 155)) <= set(matched)
    assert 0 not in matched and 155 not in matched


def test_direct_search():
    gen = np.random.default_rng(1117)
    for n in [1, 96, 1128, 4096]:
        q = gen.dirichlet(np.full(n, 0.55))
        assert seal.direct(q, select(q)) < 1e-13


def test_question_rotation_keeps_response():
    questions = [
        dict(key=("p", 1 + i), reason=None, lower=i * 9, upper=i * 9 + 5, polarity=True)
        for i in (0, 1)
    ]
    marks = [
        dict(
            interval=list(range(k * 9, k * 9 + 5)),
            quotation=[],
            arm="flat",
            mode="clean",
        )
        for k in (0, 1)
    ]
    common = dict(index=0, domain="cnn", prior=False, mode="clean", kind="bank")
    r = [dict(common, failure=None, text="no"), dict(common, failure="camera")]
    scorer = SimpleNamespace(compute_turn_score=lambda *x: {"f1": 1, "em": 1})
    a, b = grade.score_story(questions, marks, r, scorer)
    assert a["rotated"] == b["rotated"] == 0.0 and a["cosine"] == b["cosine"] == 1.0
    assert a["joint"] == 1.0 and b["joint"] == 0.0
    assert isclose(grade.report([a, b])["joint"], 0.5)
    assert a["quote_cosine"] == b["quote_cosine"] == 0.0
    assert study.PLAN == study.c.sha(study.A / "protocol.md")
