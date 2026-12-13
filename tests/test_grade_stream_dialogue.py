from types import SimpleNamespace
import numpy as np
import pytest
import torch

from radial.stream_codec import END, V
from radial.stream_foreign_words import FIRST, CLOSE
from radial.stream_folio import Folio, Glyph
from radial.stream_local_words import Bound
from research import grade_stream_dialogue as g
from research import emit_stream_dialogue as trial


def test_budgets():
    rows = [
        Bound((1,) * k, (), images)
        for k, images in ((601, (1,)), (2, ()), (801, (1,)), (1024, ()), (1200, ()), (3, (1, 3)))
    ]
    groups = list(trial.groups(rows, 1024, 256))
    assert sorted((i, k) for k, ix in groups for i in ix) == [
        (0, 256),
        (1, 256),
        (2, 224),
        (3, 1),
        (5, 256),
    ]
    assert all(len({bool(rows[i].objects) for i in ix}) == 1 for _, ix in groups)


def test_language_and_order():
    key = dict(head="舟", record="2", pronunciation="zhōu", images=["a", "b", "c"], order=[1, 2])
    fact = SimpleNamespace(text="pictorial example", field="glyph origin", section=1)
    page = SimpleNamespace(
        head="舟",
        sections=[dict(head="舟", source="glyph-origin", abridged=[], facts={fact.field: fact.text})],
    )

    def test(layout="intact", arm="direct", reverse=0, images=None, **opts):
        req = dict(reverse=reverse)
        text = "舟 zhōu pictorial example [1] \ufffc\ufffc"
        a = dict(raw=text, projection=text, stop="eos", valid=True, images=images or ["b", "c"]) | opts
        return g.score(
            arm,
            layout,
            req,
            (key, page, fact),
            a,
            dict(record=None, key="山") if layout == "common" else None,
        )

    assert test()["construction"] and test()["full_statement"]
    assert test("reverse")["main"] and not test("substitute")["main"]
    assert test("substitute", images=["c", "a"])["main"]
    assert test("substitute", reverse=1, images=["a", "c"])["main"]
    assert not test("common")["main"] and test("common")["literal"]
    assert not test(reverse=1)["main"] and test(reverse=1)["reversed"]
    assert not test(raw="舟 zhōu [G23]")["pictures"]
    assert test(raw="舟 zhōu [G2][G3]", arm="handles")["main"]
    assert not test(arm="handles", projection="舟 zhōu [G1 - G9]")["main"]
    assert not test(images=["b", "c", "c"])["main"]
    assert not test(raw="舟 zhou")["main"]
    assert not test(stop="cap")["main"]
    assert not test(valid=False)["main"]


def test_sources_and_wire():
    native, other = trial.compare.lexicons()
    a = Glyph(2, 1, bytes.fromhex("ff668800ab1c52ff"))
    b = Glyph(2, 1, bytes.fromhex("df668800ab1c52ff"))
    bank = Folio((a, b))
    packets = set()
    for arm in trial.ARMS:
        joint = native if arm == "native" else other
        first, stop = (V, END) if arm == "native" else (FIRST, CLOSE)
        acts = tuple(joint.alphabet.encode("字 一"))
        acts += tuple(joint.alphabet.encode("[G2][G1]")) if arm == "handles" else (first + 1, first)
        wire = trial.Feedback(joint)
        picked = torch.tensor([*acts, stop])
        assert (
            torch.equal(wire(0, picked, torch.zeros_like(picked)), picked)
            and wire.steps == len(acts) + 1
        )
        r = g.material(arm, dict(actions=(*acts, stop), stop="eos"), bank, native, other)
        assert r["images"] == [b.digest, a.digest]
        assert r["projection"] == "字 一\ufffc\ufffc" and r["valid"]
        packets.add(r["packet"])
    assert len(packets) == 1
    empty = g.material("native", dict(actions=[END], stop="eos"), bank, native, other)
    assert empty["cells"] == 0 and empty["images"] == []
    string = tuple(native.alphabet.encode("\ufffc"))
    r = g.material("native", dict(actions=(*string, END), stop="eos"), bank, native, other)
    assert r["images"] == [] and r["raw"] == "\ufffc"
    with pytest.raises(ValueError):
        g.material("direct", dict(actions=(FIRST + 2, CLOSE), stop="eos"), bank, native, other)


def test_joints():
    a = np.array([[[1, 1], [1, 1]], [[1, 0], [1, 1]], [[1, 1], [0, 1]]])
    b = np.ones_like(a)
    d = g.report(a)
    assert d["jointly"]["right"] == 1 and d["both"]["en"]["right"] == 2
    draws = np.array([[0, 1, 2], [2, 1, 0]])
    c = g.arrows(b, a, draws)
    assert c["joint"]["positive"] == 2 and c["equal"]["delta"] == pytest.approx(1 / 3)
    assert c["parity"] and c["superior"]
    s = g.cluster(
        [1, 0, 1, 0],
        [0, 0, 1, 1],
        ["a", "b", "b", "a"],
        np.array([[0, 1], [0, 0], [1, 1]]),
        ["en", "en", "zh", "zh"],
    )
    assert s["groups"] == 2 and s["interval"] == [0, 0]


def test_public_queries_are_not_fields_of_the_key():
    head = "例"
    images = [{"stage": "oracle"}, {"stage": "bronze"}]
    order = sorted([0, 1], key=lambda j: g.panel.h("dialogue/842001/" + head + "/" + images[j]["stage"]))
    expected = dict(index=1, order=order, head=head, statement="source", family="a", pronunciation="x")
    questions = []
    for z, t in enumerate([1, 4]):
        for d in range(2):
            a, b = [g.panel.CAPTIONS[images[j]["stage"]][z] for j in order[:: 1 - 2 * d]]
            h = g.panel.h(g.panel.FRAMES[z][t].format(c=head, a=a, b=b))
            questions.append(
                dict(example=4 + len(questions), index=1, language=z, reverse=d, form=t, sha=h)
            )
    pub = dict(index=1, order=order, queries=questions)
    g.confirm_panel(1, pub, expected, head, images)
    questions[3]["sha"] = questions[2]["sha"]
    with pytest.raises(AssertionError):
        g.confirm_panel(1, pub, expected, head, images)
