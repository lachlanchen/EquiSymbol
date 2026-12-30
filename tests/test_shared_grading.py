import numpy as np
import pytest
from research.shared_turns import grade as g, check as a, seal
from equisymbol import shared_turns as u


@pytest.mark.parametrize(
    "locale,strings,negative,text,refuse,usable,score",
    [
        ("en", ["CANNOTANSWER", "North"], False, "North", False, True, 1.0),
        (
            "en",
            ["A North", "CANNOTANSWER", "CANNOTANSWER"],
            True,
            "North",
            False,
            True,
            0.0,
        ),
        ("en", ["CANNOTANSWER"], True, "unknown", True, False, 0.0),
        ("en", ["CANNOTANSWER"], True, "unknown", False, True, 0.0),
        ("en", ["CANNOTANSWER"], True, "unknown", True, True, 1.0),
        ("en", ["The"], False, "the", False, True, 0.0),
        ("en", ["city river river"], False, "the city river", False, True, 0.8),
        ("zh", ["YES"], False, "Yes", False, True, 1.0),
        ("zh", ["全角２"], False, "全角2", False, True, 1.0),
        ("zh", ["无答案"], True, "unknown", True, True, 1.0),
        ("zh", ["书" * 130], False, "书" * 70, False, True, 0.70),
    ],
)
def test_unavailability_is_an_action(
    locale, strings, negative, text, refuse, usable, score
):
    qa = dict(answers=[dict(text=t) for t in strings], is_impossible=str(negative))
    r = dict(text=text, reject=refuse, failure=None if usable else "query")
    got = g.exchange_scores(qa, locale, r)
    assert (
        got["negative"] == negative and got["usable"] == usable and got["f1"] == score
    )
    assert a.fresh(qa, locale, usable, refuse, text) == (
        negative,
        got["missing"],
        got["em"],
        score,
    )


def test_empty_reference_and_wrong_channel():
    assert (
        g.exchange_scores(
            {"answers": []}, "en", dict(failure=None, text="unknown", reject=True)
        )["f1"]
        == 0
    )
    assert (
        g.exchange_scores(
            dict(answers=[], is_impossible=True),
            "zh",
            dict(failure=None, text="unknown", reject=True),
        )["f1"]
        == 1
    )


def test_full_recount_unequal_story_lengths_and_deployment():
    rows = []
    for p in g.PANELS:
        for arm in g.expected(p):
            for i in range(70):
                for j in range(2 + i % 3):
                    x = (
                        {"domain": g.tm.GROUPS[i % 5]}
                        if p in g.e.EXTRA
                        else dict(
                            negative=bool(i % 2), reject=bool(i % 2), missing=False
                        )
                    )
                    high = arm == "shared" or arm == "shared_jpeg"
                    point = 1.0 if high else 0.7 - 0.01 * j
                    rows.append(
                        g.row(
                            p, arm, i, i, j, f1=point, em=float(high), usable=True, **x
                        )
                    )
    metrics, pairs = g.summarize(rows)
    result = dict(scores=metrics, pairs=pairs, decision=g.decision(metrics, pairs))
    assert a.confirm(rows, result)[1] == 52
    assert a.rule(result) == ["shared"]
    assert result["decision"]["advantage"] and result["decision"]["history"] == dict(
        tagged=False, shared=True
    )
    result["pairs"]["coqa"]["shared-words"]["later"]["interval"][0] *= -1
    with pytest.raises(AssertionError):
        a.confirm(rows, result)


def test_float64_route_identity_and_rejection():
    rng = np.random.default_rng(42)
    plan = u.t.ws.m.windows(1357, 68)
    values = []
    payloads = {}
    views = []
    n = 0
    for part in plan:
        w = part.stop - part.first
        head = rng.normal(size=u.t.EXTRAS).astype("f4")
        head[9:] = 0
        head[1 + u.UNKNOWN] = 3.0
        col = rng.normal(size=(w, 4)).astype("f4")
        col[:, 1] = -np.log(w)
        col[:, 2] = col[:, 1] - 1
        col[:, 3] = 0
        header = u.unify(head)
        values.append((header, col))
        payloads[n] = header.tobytes()
        payloads[n + 1] = col.tobytes()
        views.append([n, n + 1])
        n += 2
    pred = u.t.decision(plan, values, None)
    assert pred.word == u.UNKNOWN
    r = dict(
        reject=True,
        views=views,
        word=pred.word,
        start=None,
        stop=None,
        n=1357,
        context=68,
        probability=pred.probability,
        bank_mass=pred.bank_mass,
    )
    assert seal.decision(dict(arm="shared"), r, payloads.get) == 0
    r["reject"] = False
    with pytest.raises(AssertionError):
        seal.decision(dict(arm="shared"), r, payloads.get)
