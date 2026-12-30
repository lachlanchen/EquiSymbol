"""Synthetic corruption controls only. No network or trained predictor."""

from io import BytesIO

from PIL import Image
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio
from equisymbol.visible_reply import Carrier
from research.passage_application import live as app


def test_output_and_crops_both_required():
    event = dict(
        reply=dict(stop="complete", text="x", raw="a", reading="b"),
        trace=dict(
            answer=dict(image="photo"),
            page=dict(sha="page"),
            question=dict(sha="ask"),
            cuts="c",
            query_cuts="d",
            turn=1,
            previous=False,
            word=None,
            start=3,
            end=4,
            boxes=[[9, 4, 11, 10]],
        ),
    )
    got = dict(
        stop="complete",
        text="x",
        raw="a",
        reading="b",
        picture="photo",
        page="page",
        query="ask",
        role="quote",
        upload=True,
        ask=True,
        cuts="c",
        query_cuts="d",
        turn=1,
        previous=False,
        start=3,
        end=4,
        boxes=[[9, 4, 11, 10]],
    )
    assert not app.differences(event, got)
    for k in got:
        assert app.differences(event, dict(got, **{k: "changed"})) == [k]
    assert app.differences(event, {"error": "Local reader: input"})
    missing = dict(trace=None, reply={"stop": "unavailable"})
    assert app.differences(missing, got)
    assert not app.differences(missing, {"error": "Local reader: input"})
    assert app.differences(missing, {"error": "Local reader: reader"})


def test_guard_against_cut_substitution():
    sample = Image.new("RGB", (60, 30), "white")
    sample.paste("red", (3, 3, 8, 24))
    sample.paste("black", (39, 12, 55, 16))
    rects = [[0, 0, 30, 30], [30, 0, 60, 30]]
    target = Folio(tuple(Glyph.from_image(sample.crop(box)) for box in rects))
    payload = Carrier.make(lexicon(), target).payload
    out = BytesIO()
    sample.save(out, format="PNG")
    look = dict(boxes=rects, packet=app.c.digest(payload))
    assert app.identify(out.getvalue(), look, payload)
    assert not app.identify(out.getvalue(), dict(look, boxes=rects[::-1]), payload)
    assert not app.identify(out.getvalue(), dict(look, packet="wrong"), payload)
    assert app.digest_boxes(rects) != app.digest_boxes(rects[::-1])


def test_browser_uses_first_complete_pairs_before_seeing_answers():
    rows = []
    for i in range(192):
        for k in range(2):
            for face in ("page", "phone"):
                rows.append(
                    dict(
                        part="intact",
                        ref=dict(
                            corpus="a" if i < 96 else "b",
                            position=i,
                            view=face,
                            slot=k,
                            page=str(i),
                        ),
                        trace=None if (i, k) == (0, 1) else {},
                    )
                )
    assert app.paired(rows) == {
        ("a", "page"): (4, 6),
        ("a", "phone"): (5, 7),
        ("b", "page"): (384, 386),
        ("b", "phone"): (385, 387),
    }
