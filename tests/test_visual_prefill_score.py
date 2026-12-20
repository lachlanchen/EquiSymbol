from research.visual_prefill import score as z, generate
import pytest


def saved(text, stop="close"):
    return dict(text=text, valid=True, stop=stop, visible="x")


def test_fields_do_not_help_select_an_answer():
    for key in ["svamp", "zh", "en"]:
        assert z.grade(key, saved("1+1=2\n 2.0"), "2")["hit"]
        assert not z.grade(key, saved("answer is 2"), "2")["hit"]
        assert z.grade(key, saved("answer is 2"), "2")["loose"]
        assert not z.grade(key, saved("2", "cap"), "2")["loose"]
    for key in ["science", "ceval"]:
        assert z.grade(key, saved("C"), "C")["hit"]
        assert not z.grade(key, saved("C."), "C")["hit"]
        assert z.grade(key, saved("It is C."), "C")["loose"]
        assert not z.grade(key, saved("A or C"), "C")["loose"]


def trial():
    for key in (*z.s.GROUPS, *z.s.earlier.OLD):
        views = z.p.VIEWS if key in z.s.GROUPS else [z.p.TRIAL]
        for j in range(100):
            for view in views:
                hits = [
                    j < 15,
                    j < 30,
                    j < 40,
                    j < 80 and (j != 0 or view != views[-1]),
                ]
                yield dict(
                    group=key,
                    view=view,
                    id=f"{key}/{j}",
                    scores={
                        arm: dict(
                            hit=h, loose=h, valid=True, working=False, stop="stop"
                        )
                        for arm, h in zip(z.ARMS, hits, strict=True)
                    },
                )


def test_repeated_guard_and_joint_bootstrap():
    values = list(trial())
    scores = z.compare(values, 512)
    assert scores["groups"]["svamp"]["arms"]["anticipate"]["strict"] == 79
    assert scores["macro"]["strict"]["anticipate"]["mean"] == pytest.approx(0.79)
    assert scores["groups"]["svamp"]["strict"]["anticipate"]["predict"]["loss"] == 1
    assert z.decide(scores)["keep"] == "anticipate"
    scores["groups"]["arc"]["strict"]["anticipate"]["predict"].update(gain=0, loss=3)
    assert z.decide(scores)["keep"] == "predict"
    with pytest.raises(ValueError):
        z.compare(values[1:], 10)
    with pytest.raises(ValueError):
        z.compare([values[0], *values], 10)


def test_batch_reproducibility():
    rows = [
        dict(group="svamp", positions=45 - i // 2, limit=n)
        for n in [16, 256, 512]
        for i in range(22)
    ]
    batches = list(generate.plan(rows))
    assert batches == list(generate.plan(rows))
    assert sum(map(len, batches)) == len(rows)
    for b in batches:
        assert len(set(x["limit"] for x in b)) == 1
        assert len(b) <= (12 if b[0]["limit"] <= 256 else 4)
