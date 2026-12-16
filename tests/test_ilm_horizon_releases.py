from copy import deepcopy

import pytest

from radial.ilm import future_pen as service
from research.glyph_law.future import retention, emit, translations as t
from research.stream_legend import sha, write


def replies(names):
    rows = []
    for c in ("opus", "flores"):
        for i in range(5):
            for side, lang in enumerate(("en", "zh")):
                answers = {}
                for name in names:
                    score = dict(
                        assistant=0.82, shared=0.52, detached=0.55, displaced=0.59, ahead=0.63
                    ).get(name, 0.45)
                    if name == "ahead":
                        score += (-1) ** (i + side) * 0.04
                    body = dict(grades=dict(ended_chrf=score, ended_wrong=0.11, ended=1))
                    answers[name] = body
                    if name != "assistant":
                        answers[name + "_inverse"] = body
                rows.append(dict(key=f"{c}{i}", corpus=c, direction=lang, outputs=answers))
    return rows


def test_previous_and_new_estimates():
    prior = t.base.estimates(replies(t.base.ARMS), n=5, trials=100)
    rows = replies(t.ARMS)
    stats = t.estimates(rows, n=5, trials=100)
    t.verify_earlier(stats, prior)
    verdict = t.decision(stats)
    assert verdict["passed"] and not verdict["text_parity"]
    assert stats["estimates"]["macro"]["differences"]["ahead_minus_displaced"]["lo"] == pytest.approx(
        0.04
    )
    assert stats["estimates"]["macro"]["differences"]["detached_minus_shared"]["lo"] == pytest.approx(
        0.03
    )
    rows[8]["outputs"]["ahead"]["grades"]["ended"] = 0
    assert not t.decision(t.estimates(rows, n=5, trials=100))["passed"]


def test_both_retention_controls_apply(monkeypatch):
    monkeypatch.setattr(retention.exam, "interval", lambda a, b, c: sum(b) - sum(c))
    q = {"numbers/en": [("id", "unit", dict(exact=1))]}
    inputs = {a: deepcopy(q) for a in retention.ARMS}
    inputs["address"]["numbers/en"][0][2]["exact"] = 0
    inputs["ahead"]["numbers/en"][0][2]["exact"] = 0
    result = retention.aggregate(inputs)
    assert result["numbers/en"]["vs_shared"]["ahead"] == -1
    proof = retention.preservation(result, ["numbers/en"])
    assert not proof["ahead"]["passed"] and proof["displaced"]["passed"]
    inputs["ahead"]["numbers/en"][0] = ("substituted", "unit", dict(exact=0))
    with pytest.raises(ValueError):
        retention.aggregate(inputs)


def test_new_closure_needs_both_generations(monkeypatch):
    def ok(task, old):
        assert old == "original"
        return {}, dict(shared=dict(parameters={}))

    monkeypatch.setattr(emit.parent, "check", ok)
    monkeypatch.setattr(emit, "read", lambda _p: dict(binding=1))
    monkeypatch.setattr(emit, "declarative", lambda _t: dict(base=1))

    def check(task, name, pin, reg, b):
        if pin != name:
            raise ValueError("wrong output seal")
        return dict(parameters={})

    monkeypatch.setattr(emit, "verify", check)
    task = "translations"
    accepted = dict(zip(emit.VISUAL, emit.VISUAL, strict=True))
    assert len(emit.combined(task, "original", accepted)[1]) == 4
    bad = deepcopy(accepted)
    del bad["ahead"]
    with pytest.raises(ValueError):
        emit.combined(task, "original", bad)
    with pytest.raises(ValueError):
        emit.combined(task, "original", dict(accepted, detached="ahead"))
    with pytest.raises(AssertionError):
        emit.combined(task, "missing", accepted)


def test_serving_requires_both_cards(tmp_path):
    base = tmp_path / service.model.PUBLIC
    orig = base / "shared/fit.json"
    write(orig, dict(arm="shared", weights="signed", initial=service.model.redraw.WEIGHTS))
    path = base / "future" / "ahead" / "fit.json"
    schedule = dict(
        updates=45147,
        actions=20,
        ordered="order",
        counts=dict(active=20, eligible=7, rotatable=6, draws=17),
    )
    data = dict(
        arm="ahead",
        initial="signed",
        forecast=service.PROTOCOL,
        parent=sha(orig),
        updates=45147,
        active=20,
        draws=17,
        checked_pixels=17,
        eligible=7,
        moved=0,
        predictor=dict(retained_for_inference=False),
        schedule=schedule,
        coefficient=0.5,
        horizon=8,
        order="order",
    )
    write(path, data)
    assert service._receipt("ahead", sha(path), tmp_path) == data
    for key in ("initial", "arm", "horizon", "moved", "checked_pixels", "coefficient", "forecast"):
        write(path, dict(data, **{key: "wrong"}))
        with pytest.raises(ValueError):
            service._receipt("ahead", sha(path), tmp_path)
    write(path, data)
    write(orig, dict(initial="different"))
    with pytest.raises(ValueError):
        service._receipt("ahead", sha(path), tmp_path)
