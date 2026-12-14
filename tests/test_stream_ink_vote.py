from copy import deepcopy
import numpy as np
import pytest
from research import grade_stream_count_titles as m
from research import reserve_stream_ink_titles as design


def test_coupled():
    a = [
        dict(
            pair=i // 2,
            tag=dict(ordinal=i),
            scores={k: dict(title=bool(d)) for k, d in zip(m.ARMS, (1, 0, 0, t))},
        )
        for i, t in enumerate((1, 0, 0, 1, 1, 1))
    ]
    metric = m.metrics(a, True)["title"]
    assert metric["hits"]["counts"] == 4
    sample = np.array([0.5, 0.5, 1.0])[m.draws(3)].mean(1)
    assert metric["changes"]["student"]["interval"] == np.quantile(sample, [0.025, 0.975]).tolist()
    b = deepcopy(a)
    b[1]["pair"] = 8
    with pytest.raises(AssertionError):
        m.metrics(b, True)


def test_exchange():
    def card(c):
        return dict(
            raw=dict(c=c), family="group" + c, items=[dict(stage="oracle"), dict(stage="bronze")]
        )

    a, b = card("羊"), card("日")
    answers = list(design.phrasing(0, a, b))
    assert len(answers) == 5
    assert [v[2] for v in answers] == list("羊羊日羊日")
    assert answers[2][3] == answers[1][3].replace("羊", "日")
    assert answers[3][3].replace("first", "second") == answers[4][3]
    for index, resp in enumerate(answers[:2]):
        assert all(
            resp[3]
            != p.format(
                t="羊", a=design.prior.STAGES["oracle"][index], b=design.prior.STAGES["bronze"][index]
            )
            for p in design.prior.TYPED[index]
        )


def test_recount():
    from research.check_stream_count_titles import replay

    a = [
        dict(
            pair=i // 2,
            tag=dict(ordinal=i),
            scores={k: dict(title=bool(d)) for k, d in zip(m.ARMS, (1, 0, 0, t))},
        )
        for i, t in enumerate((1, 0, 0, 1, 1, 1))
    ]
    entry = {"direct-zh": m.metrics(a, True)}
    saved = {"direct-zh": [(v["tag"]["ordinal"], v["scores"]) for v in a]}
    assert replay(entry, saved, True)["intervals"] == 3
    entry["direct-zh"]["title"]["changes"]["student"]["gains"] += 1
    with pytest.raises(AssertionError):
        replay(entry, saved, True)
