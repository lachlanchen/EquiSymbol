import numpy as np
import torch
import pytest
from PIL import Image
from research.visual_reconsideration import train, study as s
from equisymbol.visual_dialogue import (
    change_observations as obs,
    learned_return as policy,
    reconsider as m,
    search_ink,
    prompt,
    surface,
)


def test_fixed_crop():
    for box in [[0, 0, 9, 7], [97, 98, 100, 100], [48, 20, 69, 25], [0, 0, 100, 100]]:
        x, y, u, v = obs.window((100, 100), box)
        assert (
            0 <= x <= box[0] < box[2] <= u <= 100
            and 0 <= y <= box[1] < box[3] <= v <= 100
        )
        assert u - x >= 32 and v - y >= 22


def test_response_query_does_not_choose_crop():
    boxes = np.array([[1, 1, 10, 10], [19, 3, 31, 9]])
    photo = search_ink.Photograph((32, 24), boxes, np.array([0.9, 0.95]), np.eye(2))
    prior = np.array([0.01, 0.99])
    q = Image.new("L", (5, 7), 255)
    e = obs.Evidence.pick(photo, (prior, boxes / [32, 24, 32, 24]), (8, 8), q, 1)
    assert e.top == 1
    assert e.match(np.array([1.0, 0.0])) != e.match(np.array([0.0, 1.0]))
    assert e.match(None) == e.match(np.zeros(2))
    assert e.top == 1 and np.isfinite(e.features).all()
    photo = search_ink.Photograph((32, 24), boxes[:1], np.zeros(1), np.eye(1))
    e = obs.Evidence.pick(
        photo, (np.ones(1), boxes[:1] / [32, 24, 32, 24]), (1, 1), q, 1
    )
    assert np.isfinite(e.match(None)).all()


def test_three_visual_spans():
    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            return "request"

        def encode(self, *args, **kwargs):
            return [3, prompt.IMAGE_ID, 4] * 3 + [5]

    p = (
        prompt.Plane(None, (1, 4, 4)),
        prompt.Plane(None, (1, 12, 4)),
        prompt.Plane(None, (1, 6, 8)),
    )
    ids = m.expanded(Tokenizer(), p)
    assert ids.count(prompt.IMAGE_ID) == 28 and ids[5:7] == (4, 3)
    assert prompt.Prompt(ids, p).planes == p


def test_uncertainty_omits_reserved():
    z = torch.full((1, surface.SIZE), -100.0)
    z[0, -1] = 200.0
    z[0, surface.STOPS[1]] = 0.0
    z[0, 10] = 0.0
    assert np.allclose(m.uncertainty(z).tolist(), [0.5, 0.0, np.log(2.0), 0.5])


def test_benefit_examples():
    for k, score in enumerate([0.0, 0.3, 0.6, 0.9, 1.0, 1.0]):
        refs = ["９"] * k + ["x"] * (10 - k)
        assert train.credit(dict(valid=True, text="9 "), refs) == score
        assert train.credit(dict(valid=False, text="9 "), refs) == 0.0


def test_fit_exports_and_missing_transcripts():
    rnd = np.random.default_rng(1)

    def frame(letter):
        return dict(
            answer=dict(visible=letter, stop="close"),
            decisions=[rnd.normal()],
            full=[rnd.normal()],
            blank=[0.0],
        )

    entries = [
        dict(
            features=[rnd.normal()],
            first=frame("a"),
            detail=frame("a" if i % 2 else "b"),
            local=frame("b"),
        )
        for i in range(200)
    ]
    score = np.ones((200, 2)) * 0.25
    score[1::2, 0] = 0.0
    score[10:40, 1] = -1.0
    for label in ("full", "blind"):
        obj, stats = train.estimate(entries, score, np.arange(200) % 5, label)
        assert stats["different"] == 300 and stats["matched_training_forecasts"] == 700
        model = policy.Policy(obj)
        r = entries[1]
        assert model.check(r, "detail", label) == (False, None)
        first = {k: r[k] for k in ("features", "first")}
        assert model.choose(first, label) == model.choose(r, label)
        if label == "full":
            model.choose(first, "blank")
        else:
            with pytest.raises(ValueError):
                model.choose(first, "blank")


def test_pins():
    assert s.c.read(s.A / "proof.json", s.PROOF)["count"] == 20
    s.c.verify(s.PINS)


def test_score_boundaries():
    from research.visual_reconsideration import independent

    for n in range(11):
        for ok in (False, True):
            a = dict(valid=ok, text=" RIBBON ")
            answers = ["ribbon"] * n + ["text"] * (10 - n)
            assert independent.grade(answers, a, True) == round(
                10 * train.credit(a, answers)
            )
            assert independent.grade(answers, a, False) == 10 * int(ok and n > 0)


def test_photo_cluster():
    from research.visual_reconsideration import independent, assess

    generator = np.random.default_rng(13)
    table = generator.integers(0, 11, size=(12, 7))
    names = list("abcbadbtttap")
    rows = [
        dict(photo=k, answered={m: dict(units=int(z)) for m, z in zip(s.COMPARE, v)})
        for k, v in zip(names, table)
    ]
    a = assess.compare(rows, "text")
    b = independent.bootstrap(table, names, 1200450)
    np.testing.assert_allclose(b, [a[k]["interval"] for k in s.COMPARE[1:]], atol=1e-12)
    assert np.any(b[:, 0] < 0)


def test_time_arithmetic_and_commitment():
    from research.visual_reconsideration import independent, assess

    t = dict(choose_s=0.01, check_s=0.01, action="detail", final="first")
    r = dict(
        first=dict(reading_s=1.0),
        local=dict(reading_s=1.8),
        detail=dict(reading_s=2.0, match_s=0.3),
        observe_s=0.5,
        question_s=0.1,
        choices=dict(full=t, blank=t, blind=t),
    )
    assert assess.route(r, "unchecked") == "detail"
    assert assess.route(r, "full") == "first"
    for name, z in zip(s.COMPARE, [3.92, 3.61, 3.92, 3.92, 1.1, 2.1, 3.4]):
        assert assess.seconds(r, name) == pytest.approx(z)
        assert independent.reading_time(name, r, "detail") == pytest.approx(z)
