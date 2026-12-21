from copy import deepcopy
import numpy as np
import pytest
from research.ink_prediction import assess as a, study, emit


def test_scoring_repeated_normalized_answer_and_truncation():
    engine = a.evaluator()

    def trial(text, stop="stop", hits=2):
        record = dict(text=text, stop=stop, feedback=[1], size=1, visible="x")
        return a.value(engine, ["two"] * hits + ["three"] * (10 - hits), record)

    for n, want in enumerate([0, 0.3, 0.6, 0.9, 1.0, 1.0]):
        assert trial("The 2.", hits=n)["primary"] == pytest.approx(want)
    assert trial("2", "cap")["primary"] == 0
    assert trial("2", "cap")["mmf"] == pytest.approx(0.6)
    assert trial("  ")["blank"]
    assert trial(None)["primary"] == 0


def test_photo_bootstrap_reuses_the_entire_photograph():
    x = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [0.0, 1.0]])
    groups = ["one", "one", "one", "two", "three"]
    size, lim = a.boot(x, groups, 137)
    rng = np.random.Generator(np.random.PCG64(study.SEED))
    expected = []
    for _ in range(137):
        rows = [
            i
            for k in rng.integers(3, size=3)
            for i, g in enumerate(groups)
            if g == ["one", "two", "three"][k]
        ]
        expected.append(x[rows].mean(0))
    assert size == 3
    np.testing.assert_allclose(lim, np.percentile(expected, [2.5, 97.5], axis=0))


def test_decision():
    paired = {
        f"ink-{arm}/{v}": dict(lower=0.0123 if v == "photograph" else -0.0099)
        for arm in study.ARMS[:-1]
        for v in study.MODES
    }
    old = {
        k: {"paired": {"ink-answer/photograph": dict(mean=-0.0098)}}
        for k in a.grade.MAIN[:4]
    }
    assert a.decision({"paired": paired}, old)["eligible"]
    old["book"]["paired"]["ink-answer/photograph"]["mean"] = -0.0201
    assert not a.decision({"paired": paired}, old)["eligible"]
    assert a.decision({"paired": paired}, old)["transfer"]
    paired["ink-shuffle/photograph"]["lower"] = 0.0
    assert not a.decision({"paired": paired}, old)["transfer"]


def test_retention_overlapping_triples():
    data = [
        {
            "task": "book",
            "id": slot,
            "slot": slot,
            "subset": "roots",
            "family": "root",
            "scores": {
                arm: {
                    v: dict(
                        exact=i > slot,
                        score=float(i > slot),
                        blank=False,
                        malformed=False,
                        clean=True,
                        stop="close",
                        feedback=1,
                        size=2,
                        output=slot,
                    )
                    for v in ("photograph", "replacement")
                }
                for i, arm in enumerate(study.ARMS)
            },
        }
        for slot in (0, 1)
    ]
    ret = a.breadth(data)
    assert ret["book"]["paired"]["ink-answer/photograph"]["mean"] == 1.0
    assert ret["book/roots"]["paired"]["ink-shuffle/photograph"]["mean"] == 0.0
    assert set(ret["book"]["metrics"]) == set(study.ARMS)


def test_joint_guard_no_label_read(monkeypatch):
    fake = {"cases": 53084, "emissions": ["one"] * 4}
    monkeypatch.setattr(a.s, "read", lambda *args: fake)
    monkeypatch.setattr(
        a.audit,
        "records",
        lambda *args, **kw: iter([(emit.SCENES, "answer", iter([]))]),
    )
    with pytest.raises(ValueError, match="Missing"):
        a.authenticate("fixture")


def test_missing_or_reordered_shard():
    turns = [
        {"variants": {v: {"ids": [42] * n} for v in study.MODES}}
        for n in (1000, 1080, 820)
    ]
    batch = emit.plan(turns)
    assert sum(map(len, batch)) == 6 and all(
        max(r.n for r in b) * len(b) <= 4096 for b in batch
    )
    desc = dict(
        stamp="x",
        files={emit.ITEMS: "a", emit.PACKETS: "b"},
        first=0,
        groups=len(batch),
        batch_s=[1.0] * len(batch),
        cases=6,
        schedule=emit.responses.order(batch),
    )
    emit.validate(desc, batch, 0, "x")
    bad = deepcopy(desc)
    bad["cases"] -= 1
    with pytest.raises(ValueError):
        emit.validate(bad, batch, 0, "x")
    with pytest.raises(ValueError):
        emit.validate(desc, list(reversed(batch)), 0, "x")
