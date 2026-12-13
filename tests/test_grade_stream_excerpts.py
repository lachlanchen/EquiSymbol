import pytest
from PIL import Image
import numpy as np
from radial.stream_codec import END, V
from radial.stream_folio import Glyph
from research import grade_stream_excerpts as g


@pytest.fixture
def basis():
    return dict(
        head="例",
        tone=dict(body="lì", section=1),
        meaning=dict(body="an example", section=1),
        origin=dict(body="Two strokes.", section=2),
        pictures=["one", "two"],
    )


def answer(value="Two strokes. [2]", header="例 li\u0300 [1]", pictures=("one", "two")):
    return dict(images=list(pictures), raw=f"{header}\n\ufffc\ufffc\n{value}", valid=True, stop="eos")


def test_historical_conditions(basis):
    ok = answer("two    STROKES. [2]")
    assert g.history(basis, 1, ok, True)["main"]
    assert not g.history(basis, 0, ok, True)["main"]
    for item in (
        answer("Two strokes. [1]"),
        answer(header="例 lí [1]"),
        answer(header="x\n例 lì [1]"),
        answer(header="例 lìng"),
        answer(header="例"),
        answer(pictures=("two", "one")),
        answer(pictures=("one",)),
        answer("an example [1]\nTwo strokes. [2]"),
        answer("[G1] Two strokes. [2]"),
        dict(ok, valid=False),
        dict(ok, stop="cap"),
    ):
        assert not g.history(basis, 1, item, True)["main"]
    wrong = g.history(basis, 1, ok, False)
    assert not wrong["main"] and wrong["full"] and wrong["only"] and not wrong["words"]
    assert g.history(basis, 0, answer("an example [1]"), True)["main"]


def test_value_requires_consultation():
    d = dict(values=["spelling", "sound"])
    ok = dict(raw="Ｓpelling", valid=True, stop="eos")
    assert g.dictionary(d, 0, ok, True)["main"]
    assert g.dictionary(d, 1, ok, True)["other"]
    assert not g.dictionary(d, 0, ok, False)["main"]
    miss = g.dictionary(d, 0, dict(ok, raw="a spelling"), True)
    assert miss["contains"] and not miss["main"]


def test_open_drawing_and_title():
    codec, joint = g.docs.language()
    tile = Glyph.from_image(Image.frombytes("RGBA", (3, 9), bytes(range(3 * 9 * 4))))
    prompt = (42, 43)
    a = dict(
        prompt=g.fingerprint(joint.code, g.Bound(prompt, (), (27,))),
        actions=[*codec.encode("例 lì"), V, END],
        stop="eos",
        length=len(prompt),
    )
    z = g.restore_answer(joint, a, prompt, (27,), [tile], 256)
    assert z["images"] == [tile.digest] and z["raw"] == "例 lì\ufffc" and z["valid"]
    with pytest.raises(AssertionError):
        g.restore_answer(joint, a, prompt, (28,), [tile], 256)
    with pytest.raises(AssertionError):
        g.restore_answer(
            joint, dict(a, actions=a["actions"][:-1], stop="cap"), prompt, (27,), [tile], 256
        )


def test_measures_are_family_paired():
    groups = {
        (arm, key): [
            dict(
                family=j,
                question=4 * j + 2 * z + t,
                language=z,
                task=t,
                grade={"main": arm == "continued" and j != 2 and not (z == 1 and t == 1)},
            )
            for j in range(4)
            for z in range(2)
            for t in range(2)
        ]
        for arm in g.ARM
        for key in g.POLICIES
    }
    metrics = g.changes(groups, True)
    assert metrics["counts"]["continued"]["given"]["main"]["both"]["en"]["right"] == 3
    assert metrics["counts"]["continued"]["given"]["main"]["both"]["zh"]["right"] == 0
    assert metrics["delta"]["given"]["en"]["delta"] == 0.75
    assert metrics["versus_given"]["continued"]["moved"]["en"]["interval"] == [0.0, 0.0]
    s = g.resamples(4)
    assert np.array_equal(s, np.random.Generator(np.random.PCG64(848103)).integers(0, 4, (10000, 4)))
