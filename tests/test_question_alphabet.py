from types import SimpleNamespace
import numpy as np
from research.question_alphabet import emit, reopen, grade, check


def test_shifts_only_control_rows():
    assert emit.shift((0, 1, 2, 3, 4, 5), 4, 2) == (0, 1, 2, 3, 6, 7)


def test_input_restriction_retains_new_embeddings_but_narrows_head():
    prior = SimpleNamespace(head="short")
    wide = SimpleNamespace(head="all", embedding=object())
    q = emit.branches(prior, wide)
    assert q["input"].embedding is wide.embedding
    assert q["input"].head == "short" and q["original"] is prior
    assert q["output"] is q["both"] is wide and wide.head == "all"


def test_three_replay_tests_include_stop_and_boundaries():
    a = dict(
        text="AB",
        output="21",
        actions=[4, 3],
        widths=[2],
        stop="eos",
        trace=[[12], [0]],
    )
    assert reopen.same(a, {**a, "stop": "limit"}) == (True, False, True, False)
    assert reopen.same(a, {**a, "widths": [1, 1], "trace": [[4], [3], [0]]}) == (
        True,
        True,
        False,
        False,
    )
    assert reopen.same(None, None) == (True,) * 4


def test_factorial_interaction():
    grid = np.array([[int(x) for x in f"{k:04b}"] for k in range(16)]).T
    for name, x in check.contrasts(*grid).items():
        assert np.array_equal(x, np.array(grade.COEFFICIENTS[name]) @ grid)
    assert check.contrasts(0, 1, 1, 0)["interaction"] == -2


def test_covered_fields():
    t = SimpleNamespace(
        abc=SimpleNamespace(indices={(3,): 10, (5,): 11}),
        material=lambda x: tuple(dict(A=3, B=5, C=6).get(c, 1) for c in x),
    )
    assert grade.spellable(t, "AB")
    assert not grade.spellable(t, "ABC") and not grade.spellable(t, "Z")
    assert not grade.spellable(t, " ")
