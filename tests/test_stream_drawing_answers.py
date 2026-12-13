import json
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from radial.stream_folio import Glyph
from radial.stream_drawing_book import Suggestion
from radial.stream_example_bank import Observation
from research import grade_stream_drawing_answers as grade
from research import identify_stream_drawing as identify


def test_averaging_and_swap_intervals():
    tags = [
        dict(
            index=i,
            prior=True,
            partner=i == 1,
            typed=i == 0,
            stratum="typed" if i == 0 else "other",
            source="unknown",
            field="analysis",
        )
        for i in range(64)
    ]
    optical = [
        dict(
            earlier=False,
            status="linked" if i < 40 else "low_confidence",
            accepted=i < 40,
            **{view: i < 38 for view in identify.VIEWS},
        )
        for i in range(64)
    ]
    votes = []
    for i in range(64):
        for case in grade.packets.MODES:
            for z in (0, 1):
                for mode in grade.run.ARMS:
                    selected = case == "given" or (case == "original" and i < 38)
                    credit = selected and (case == "given" or i < 34 or (i == 34 and not z))
                    sc = {k: credit for k in grade.METRICS}
                    sc["entry"] = selected
                    votes.append(dict(mode=mode, case=case, index=i, language=z, scores=sc))
    x = grade.reports(tags, votes, optical)
    assert x["recommend"] and x["improves_on_earlier"] and x["accepted"] == 40
    assert x["complete_accepted"] == 69 / 80 and x["accepted_correct"] == 38
    assert x["partner_minus_native"]["original"]["interval"] == [0.0, 0.0]
    n = x["writing"]["native"]
    assert n["failures_after_retrieval"] == 7
    assert n["counts"]["original"]["main"] == dict(both=34, en=35, zh=34, total=69)
    assert n["counts"]["selective"]["families"] == 64
    assert n["accepted"]["families"] == 40
    assert n["changes"]["given"]["main"]["losses"] == 128 - 69
    for stage in optical:
        stage["accepted"] = False
        stage["status"] = "low_confidence"
    y = grade.reports(tags, votes, optical)
    assert y["complete_accepted"] is None and y["accepted"] == 0 and not y["recommend"]


def test_no_transcription_or_title_in_image_call():
    s = Image.new("L", (32, 32), 255)
    ImageDraw.Draw(s).line((4, 7, 27, 19), 0, 3)
    cell = Glyph.from_image(s, suggested="二")
    calls = []

    def call(raw):
        assert isinstance(raw, bytes)
        from radial.stream_example_bank import one

        c = one(raw)
        calls.append(c)
        return Suggestion(Observation(c, None, None, ()), None, 0.0, None, "blank", None)

    out = identify.predict(SimpleNamespace(read=call), cell)
    assert len(calls) == 4 and all(c.suggested is None for c in calls)
    assert [c.width for c in calls] == [32, 66, 32, 64]
    assert (
        np.asarray(calls[0].original())[:, :, :3] + np.asarray(calls[2].original())[:, :, :3] == 255
    ).all()
    assert out == json.loads(json.dumps(out))


def test_moved_records_and_dependent_replies():
    row = dict(earlier={"first": "a"}, original={"first": "b"})
    other = dict(original={"first": "c"})
    q = grade.packets.articles(0, row, other, dict(record="d", head="name"))
    assert [q[k]["first"] for k in grade.packets.MODES] == ["a", "b", "c", "d"]
    a = np.array([[True, False], [False, True]])
    b = np.zeros_like(a)
    fixed = grade.contrast(a, b, np.array([[0, 0], [0, 1], [1, 1]]))
    assert fixed["interval"] == [0.5, 0.5] and fixed["current"] == 2 and fixed["gains"] == 2
