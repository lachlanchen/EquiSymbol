"""Rehearse source pixels, scoring and the uncached query boundary on one artificial page."""

import json
from research.pooled_reader import transfer as t, transfer_grade as g
from equisymbol import pooled_reader as pool
from contextlib import ExitStack
from io import BytesIO
from zipfile import ZipFile

import torch
from equisymbol.answer_prediction import Reader, AnswerPredictor
from equisymbol.visual_anchors import Camera, QuestionCamera
from equisymbol.anchor_reader import AnchorReader
from research.visual_anchors import emit, grade, time


def test_pages_with_all_pooled_readouts():
    large = emit.large
    torch.manual_seed(2743)
    n = Camera().eval().requires_grad_(False)
    reader = Reader(AnswerPredictor().eval().requires_grad_(False), arm="predict", compiled=False)
    pipe = AnchorReader(reader, QuestionCamera(n, compiled=False))
    candidates = {
        k: AnchorReader(
            pool.Reader(
                pool.PooledReader(fixed=k == "fixed").eval().requires_grad_(False),
                k,
                None,
                compiled=False,
            ),
            pipe.layer.eye,
        )
        for k in t.NAMES
    }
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

        def check_against(crop, score):
            avec = stack.enter_context(ZipFile(BytesIO(), "w"))
            used = set()
            new = t.group(candidates, press, data, pictures, avec, used, d)

            def file(obj):
                return json.loads(json.dumps(obj, allow_nan=False))

            assert t.signals(t.for_arm(new, "aligned")) == t.signals(file(crop))
            seen = set()
            rec = g.assess(
                file(new),
                press,
                avec,
                pictures,
                seen,
                file((crop, data, target, complete, prior, old)),
                file(score),
            )
            assert seen == used == set(avec.namelist())
            return rec

        n.locate.bias.data[0] = -50
        failure = emit.page(pipe, questions, png, data, d, answers, set())
        check = grade.assess(
            press, answers, pictures, set(), (failure, data, target, complete, prior, old)
        )
        assert all(out["failed"] == "camera" for out in check["scores"]["linked"])
        assert all(x["failed"] == "camera" for x in check_against(failure, check)["image"]["aligned"])
        hook = n.register_forward_hook(centers)
        seen = set()
        n.offset.data.fill_(12.0)
        new = emit.page(pipe, questions, png, data, d, answers, seen)
        assert new["image"]["visible"] > 0
        scored = grade.assess(press, answers, pictures, set(), (new, data, target, complete, prior, old))
        assert scored["links"]["linked"]["links"] > 0 and not scored["links"]["erased"]
        r = check_against(new, scored)
        for x in new["records"]:
            if x["arm"] == "linked":
                timed = time.once(pipe, d, questions[x["slot"]], png, x["result"])
                assert not timed["failed"]
        hook.remove()
    for v in ("image", "glyph"):
        charts = g.statistics(
            [r | dict(key=k) for k in grade.sources.COLLECTIONS for _ in range(64)], v, reps=32
        )
        assert charts["parameters"]["ratio"] > 100
        assert all(
            k in charts["comparisons"] for k in ("offset", "blocked", "fixed", "pages", "predict")
        )
