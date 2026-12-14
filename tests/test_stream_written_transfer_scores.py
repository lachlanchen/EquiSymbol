from PIL import Image
import pytest
from research import score_stream_written_transfer as grade
from radial.stream_folio import Glyph, Folio

A, B = (Glyph.from_image(Image.new("RGBA", (17, i), (0, 8, 0, 128))).anonymous() for i in [8, 9])


def answer(images, stop="eos"):
    return dict(
        raw="\ufffc" * len(images),
        hash=Folio(tuple(images)).fingerprint,
        stop=stop,
        valid=True,
        controls=[],
        images=[g.digest for g in images],
        cells=len(images),
    )


def test_exact_physical_ends():
    assert grade.score_image(answer([A]), A, B)["exact"] == 1
    assert not grade.score_image(answer([A], "limit"), A, B)["exact"]
    assert grade.score_image(answer([A], "span"), A, B, selector=True)["exact"]
    assert grade.score_image(answer([B]), A, B)["foil"]
    both = grade.score_image(answer([B, A]), A, B)
    assert not both["exact"] and both["extra"] and both["both_pictures"]
    assert grade.score_image(answer([]), A, B)["neither"]
    with pytest.raises(ValueError):
        grade.score_image(dict(answer([B]), hash=answer([A])["hash"]), A, B)
    with pytest.raises(ValueError):
        grade.score_image(answer([A]), A, A)


def test_reverse_order_and_unit_contrast():
    q = dict(context="up and down", chunks=["", " and ", ""], questions=["top", "low"])
    r = dict(language="en", rank=5, track="original")
    key = dict(rank=5, slot=[1, 0], offsets=[[7, 11], [0, 2]], answers=[["down"], ["up"]])
    outputs = {}
    for side in (0, 1):
        for erase in (0, 1):
            for mode in grade.study.TILES:
                arms = {}
                for k in grade.TEXT if mode == "original" and erase == 0 else grade.PAGES:
                    selector = k in ("pages", "visual")
                    stop = "span" if selector else "eos"
                    slot = 0 if erase else (1 - side) ^ (mode == "exchange")
                    if mode == "original":
                        ans = dict(
                            answer([], stop), raw=["up", "down"][1 - side] if not erase else "down"
                        )
                    else:
                        ans = answer([(A, B)[slot]], stop)
                    arms[k] = ans
                outputs[(side, mode, erase)] = arms
    log = list(grade.evaluate([(q, r, (A, B), outputs)], [key]))
    report = grade.report(log)
    assert report["text"]["full"]["scores"]["cue"]["all_correct"] == 1
    pictures = report["pictures"]["full"]
    assert pictures["scores"]["writer"]["all_correct"] == 1
    assert pictures["intact_minus_blank"]["pages"]["all_correct"]["interval"] == [1, 1]
    assert pictures["intact_minus_blank"]["writer"]["exact"]["delta"] == 0.5
    assert pictures["writer_minus_control"]["visual"]["all_correct"]["delta"] == 0
    assert report["same_width_blank"]["families"] == 1
    assert not grade.decision({"original": {"en": report}})["passed"]
    with pytest.raises(ValueError):
        grade.report(log[:-1])
