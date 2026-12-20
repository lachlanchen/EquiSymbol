from itertools import product
import pytest
from research.visual_library import transfer as t


def answer(order, scores):
    actions = [z.index(max(z)) for z in scores]
    if actions[-1]:
        scores = scores + [[3, 0, 0]]
        actions.append(0)
    return dict(
        input=dict(slots=list(order)),
        answer=dict(
            logits=scores,
            actions=actions,
            stop="stop",
            marks=[order[k - 1] for k in actions if k],
        ),
    )


def test_prefix_and_stop():
    a = answer("ab", [[0, 5, 1], [0, 7, 6]])
    b = answer("ba", [[19, 20, 24], [0, 7, 6]])
    r = t.compare(a, b)
    assert not r["same"] and not r["certificate"] and len(r["steps"]) == 2
    assert r["steps"][0]["w"] == 0 and r["steps"][0]["same"]
    c = answer("ba", [[19, 20, 24], [100, 106, 107]])
    r = t.compare(a, c)
    assert r["same"] and r["certificate"] and len(r["steps"]) == 3
    g = t.tally([dict(first=False, second=False, **r)])
    assert (
        g["different_digits_same_ink"] == g["certified_wrong"] == g["stop_tests"] == 1
    )
    with pytest.raises(ValueError):
        t.compare(a, answer("ac", [[0, 6, 0]]))
    with pytest.raises(ValueError):
        t.compare(a, answer("aa", [[0, 6, 0]]))


def test_equality_is_not_sufficient():
    a = answer("ab", [[0, 2, 1]])
    b = answer("ba", [[0, 2, 2]])
    r = t.compare(a, b)
    assert not r["same"] and not r["certificate"]
    assert r["steps"][0]["g"] == r["steps"][0]["w"] == 1


def test_every_discrete_pair():
    xs = list(product((-2.125, -0.25, 0.0, 0.125), repeat=3))
    yes = counter = 0
    for s, m in product(xs, repeat=2):
        x, y = answer("ab", [list(s)]), answer("ba", [list(m)])
        r = t.compare(x, y)
        if r["certificate"] or r["reverse_certificate"]:
            yes += 1
            assert r["same"]
        if r["same"] and not r["certificate"]:
            counter += 1
    assert yes > 0 and counter > 0


def test_survive_scaling():
    u, v, d = t.same_unit([3.0, 0.0], [0.5, 5e-324])
    assert d == 1 << 1074 and u[0] == 3 * d and v[1] == 1
