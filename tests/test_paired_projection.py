from types import SimpleNamespace
import pytest
from equisymbol.compose import compose
from equisymbol.paired_stream import PairedStrip, parts
from research.paired_stream.browser import altered
from research.paired_stream.check import scores
from research.paired_stream.base import state, canonical


def test_decision_projection():
    meta = dict(
        native=True,
        action="quote",
        mass=0.875,
        windows=1,
        release="a",
        locations=[dict(kind="quote", start=0, stop=1)],
        used_previous=False,
        changed=[0],
        strips={
            k: dict(packet=k, png=k + "-png")
            for k in ("question", "capture", "page", "view", "answer", "original")
        },
    )
    original = canonical(state(meta))
    assert (
        canonical(state(dict(meta, seconds=100, restore_s=2.0, document="x")))
        == original
    )
    assert canonical(state(dict(meta, mass=0.876))) != original
    assert (
        canonical(state(dict(meta, locations=[dict(start=1, stop=2, kind="quote")])))
        != original
    )
    for key in meta["strips"]:
        assert (
            canonical(
                state(
                    dict(
                        meta,
                        strips={
                            **meta["strips"],
                            key: dict(packet="other", png=key + "-png"),
                        },
                    )
                )
            )
            != original
        )


def test_position_alone_does_not_return_raw_crops():
    region = [12, 23, 35, 48]
    old = dict(
        action="quote",
        strips=dict(
            page=dict(packet="raw", marks=2, boxes=[region, [100, 50, 110, 70]]),
            answer=dict(text="A"),
        ),
        locations=[dict(kind="quote", start=0, stop=1)],
    )
    meta = dict(old, strips=dict(old["strips"], page=dict(marks=2, packet="reading")))
    key = dict(text="A", boxes=[region])
    correct = scores(old, old, SimpleNamespace(characters=["A"]), key)
    proposed = scores(old, meta, SimpleNamespace(characters=["A"]), key)
    assert correct["hit"] and proposed["exact"] and proposed["aligned"]
    assert not proposed["hit"] and not proposed["original"]
    wrong = dict(old, locations=[dict(kind="quote", start=1, stop=2)])
    assert not scores(old, wrong, SimpleNamespace(characters=["A"]), key)["located"]


def test_question_without_answer_and_changed_source():
    a = compose("昔日").page
    b = compose("今日").page
    shot = SimpleNamespace(
        record={"reader": "printed", "input": "image", "question_input": "image"},
        strips=dict(page=a, capture=a, question=b),
    )
    pg = PairedStrip.from_answer(shot)
    q = PairedStrip.from_answer(shot, "question")
    assert pg.original == pg.reading == q.original and q.reading != q.original
    assert parts(altered(q.eqr))[1] == parts(q.eqr)[1]
    shot.record["input"] = "glyphs"
    with pytest.raises(ValueError):
        PairedStrip.from_answer(shot)
