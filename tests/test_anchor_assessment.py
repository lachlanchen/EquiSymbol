"""Rehearse source pixels, scoring and the uncached query boundary on one artificial page."""

from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from zipfile import ZipFile

import torch
from equisymbol.answer_prediction import Reader, AnswerPredictor
from equisymbol.visual_anchors import Camera, QuestionCamera
from equisymbol.anchor_reader import AnchorReader
from research.visual_anchors import emit, grade, time


def test_page_checks_across_conditions():
    large = emit.large
    torch.manual_seed(2743)
    n = Camera().eval().requires_grad_(False)
    reader = Reader(AnswerPredictor().eval().requires_grad_(False), arm="predict", compiled=False)
    pipe = AnchorReader(reader, QuestionCamera(n, compiled=False))
    layer = large.VisualInput(match=False, device="cpu")
    d = torch.device("cpu")
    press = large.Press()
    data = dict(
        key="en-news",
        id="mock",
        passage="Leaves cover the stone wall.",
        questions=["What is covered?", "What grows?"],
    )
    target = dict(key=data["key"], id=data["id"], targets=[[[17, 27]], [[0, 6]]])
    typed, questions, page, _ = press.item(data)
    png = large.png(page)
    assert typed.fingerprint == press.stream(data["passage"], "en").fingerprint
    with ExitStack() as stack:
        pictures, previous, answers = [stack.enter_context(ZipFile(BytesIO(), "w")) for _ in range(3)]
        models = {k: pipe for k in large.ARMS}
        old = large.page(models, data, press, layer, d, (pictures, set(), previous, set()))
        prior = grade.verify.source(press, data, old, pictures, previous, (set(), set()))
        complete = grade.before.join(prior, target, data)

        # Exercise both a failed cut and an output with all expected links.
        def centers(module, inputs, result):
            field, state = result
            field.fill_(0.0)
            field[..., 0] = -6.0
            field[:, 7:-4:9, 0] = 6.0
            return field, state

        n.locate.bias.data[0] = -50
        failure = emit.page(pipe, questions, png, data, d, answers, set())
        check = grade.assess(
            press, answers, pictures, set(), (failure, data, target, complete, prior, old)
        )
        assert all(out["failed"] == "camera" for out in check["scores"]["linked"])
        hook = n.register_forward_hook(centers)
        seen = set()
        n.offset.data.fill_(12.0)
        new = emit.page(pipe, questions, png, data, d, answers, seen)
        assert new["image"]["visible"] > 0
        scored = grade.assess(press, answers, pictures, set(), (new, data, target, complete, prior, old))
        assert scored["links"]["linked"]["links"] > 0 and not scored["links"]["erased"]
        for x in new["records"]:
            if x["arm"] == "linked":
                timed = time.once(pipe, d, questions[x["slot"]], png, x["result"])
                assert not timed["failed"]
        hook.remove()
    charts = grade.summary(
        [scored | dict(key=k) for k in grade.sources.COLLECTIONS for _ in range(64)], reps=32
    )
    assert charts["parameters"]["ratio"] > 100
    assert "linked-pages" in charts["macro_contrasts"]


def test_effect_of_an_intact_pair_on_each_primary_difference():
    rows = []
    for name in grade.sources.COLLECTIONS:
        for i in range(64):
            attainable = {"full": [[1], [2]], "small": [[1], [2]]}
            values = {
                a: [
                    dict(failed=None, exact=(a == "linked" and i % 2 == 0), strict=False)
                    for _ in range(2)
                ]
                for a in grade.ARMS
            }
            rows.append(
                dict(
                    key=name,
                    reachable=attainable,
                    scores=values,
                    links={a: Counter() for a in emit.VIEWS},
                    printed=32,
                    full=31,
                    small=31,
                )
            )
    result = grade.summary(rows, reps=64)
    assert result["useful_links"] and result["smaller_100x"] and result["macro"]["linked"] == 0.5
    assert all(c["arms"]["linked"]["both"] == 32 for c in result["collections"].values())
    for r in rows:
        for c in r["scores"]["pages"]:
            c["exact"] = True
    assert not grade.summary(rows, reps=64)["smaller_100x"]
