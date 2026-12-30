"""No tasks, answer corpus, learned model or GPU needed."""

import pytest
from types import SimpleNamespace as NS

from equisymbol.document_eye import brief_answer as brief
from research.answer_briefly import grade, check, questions, study as s


@pytest.mark.parametrize("route", ["symbols", "vision", "combined"])
def test_one_user_instruction(monkeypatch, route):
    inputs = []

    def encode(t, body, counts):
        inputs.append((body, counts))
        return (brief.prompt.IMAGE_ID,) * sum(counts) + (
            (1,) if len(inputs) == 1 else (2,)
        )

    monkeypatch.setattr(brief.prompt, "script", encode)
    plane = NS(length=4)
    prompt = NS(
        planes=() if route == "symbols" else (plane,),
        ids=(1,) if route == "symbols" else (brief.prompt.IMAGE_ID,) * 4 + (1,),
    )
    q = NS(lexical=lambda tok: "一")
    side = q if route == "combined" else None
    monkeypatch.setattr(brief, "select", lambda *a, **k: (prompt, route, side))
    target, via, suggestion = brief.close_question(
        NS(proc=NS(tokenizer=None)), q, symbols=True, camera=None
    )
    assert via == route and target.planes == prompt.planes and suggestion is side
    entered = inputs[0][0][-1]
    assert entered == (
        "一" if route == "symbols" else brief.prompt.SINGLE + ("\n一" if side else "")
    )
    assert inputs[1][0][-1] == entered + "\n" + brief.REQUEST
    assert inputs[0][1] == inputs[1][1] and target.ids[-1] == 2
    with pytest.raises(ArithmeticError):
        brief.close_question(NS(proc=NS(tokenizer=None)), q, symbols=True, camera=None)


def test_caps_keep_zero_and_rotation():
    bank = []
    src = []
    replies = []
    n = 8
    for i in range(n):
        bank.append(
            dict(
                example_id=i,
                queries={k: "?" for k in s.LANGS},
                answers={k: [dict(text="Tuesday", type="entity")] for k in s.LANGS},
            )
        )
        for j, k in enumerate(s.LANGS):
            offset = i * 3 + j
            order = questions.order(offset)
            assert order[0] == s.ARMS[offset % 6]
            src.append(
                dict(
                    id=i,
                    category="entity",
                    question="?",
                    lang=k,
                    group=i,
                    arm_order=order,
                    ordinal=offset,
                )
            )
            for arm in order:
                ended = arm not in ("vision", "photograph")
                fast = arm == "symbols"
                replies.append(
                    dict(
                        arm=arm,
                        lang=k,
                        group=i,
                        ordinal=offset,
                        route=arm,
                        steps=1,
                        chars=7,
                        positions=9,
                        stop="close" if ended else "cap",
                        suggestion=None,
                        text="Tuesday",
                        seconds=0.5 if fast else 1.0 if ended else 2.0,
                        failed=False,
                        valid=ended,
                    )
                )
    scores = list(grade.score(src, replies, bank))
    outcome = grade.analyse(scores, n)
    assert [
        outcome["decision"][k]["eligible"]
        for k in ("short", "print", "symbols", "combined")
    ] == [True, True, True, False]
    assert outcome["joint"]["vision"]["occurrence"] == [n, 0, 0, 0]
    compare = check.intervals(
        {k: [v for v in scores if v["arm"] == k] for k in s.ARMS},
        outcome["contrasts"],
        n,
    )
    assert compare["max_error"] < 1e-12
