import pytest
import torch
from radial.stream_codec import END
from radial.stream_language import StreamLM, LanguageConfig
from research.stream_exam_kit import System, native_codec
from research.stream_exam_runtime import Evaluation
from research.stream_choice_cycles import ARMS
from research.grade_stream_cycles import one, total
from research.score_stream_cycles import vector, check


def trial(n):
    # The latent best option is the last one. Last label is expensive.
    offsets = list(range(0, n * 10, 10))
    return [[[2 + n - ((i + j) % n) + i, offsets[j] + 1] for j in range(n)] for i in range(n)]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_rotation_cancels_arbitrary_additive_label_penalty(n):
    r = one(trial(n), [n - 1])
    assert r["joint"] and r["margin"] == 1 and r["index"] == n - 1 and not r["original"]
    assert not r["stable"] and not r["all"] and r["order_ties"] == 0
    assert r["spelling"] and r["mass"] < 1
    for k in range(n):
        new = one(trial(n)[k:] + trial(n)[:k], [(n - 1 - k) % n])
        assert new["joint"] and new["margin"] == r["margin"] and new["index"] == (n - 1 - k) % n


def test_ties_duplicates_termination_and_correlation():
    r = one([[[4, j] for j in range(3)] for i in range(3)], [0, 1])
    assert r["index"] == 0 and r["joint_tie"] and not r["order_ties"] and r["both"] and not r["all"]
    r = one([[[3, 6], [5, 0]], [[5, 0], [3, 6]]], [1])
    assert r["joint"] and not r["spelling"] and r["all"] and r["stable"]
    t = one([[[3, 3], [3, 3]]] * 2, [1])
    assert t["order_ties"] == 2 and t["joint_tie"] and not t["joint"]
    rows = [dict(group="a", values={ARMS[0]: a, ARMS[1]: b}, chance=0.5) for a, b in [(r, t), (t, r)]]
    result = total(rows)
    assert result["paired"]["model"]["ci95"] == [0.0, 0.0] and result["paired"]["model"]["wins"] == 1
    assert result["units"] == 1


def test_nonfinite_overcount_and_reorder_rejected():
    s = dict(i=1, order=0, content="x")
    table = [dict(**s, options=2)]
    for scores in ([[0.0, 0.0], [0.01, 0.01]], [[1.0, 2.0], [float("nan"), 1.0]], [[1.0, 2.0]]):
        with pytest.raises(AssertionError):
            check(table, [dict(**s, scores=scores)])
    for key in s:
        with pytest.raises(AssertionError):
            check(table, [{**s, key: None, "scores": [[1.0, 1.0]] * 2}])


def test_right_padded_mixed_word_lengths():
    torch.manual_seed(666)
    net = StreamLM(
        LanguageConfig(width=32, heads=4, kv=2, hidden=48, depth=2, tail=4096, tail_rank=16)
    ).eval()
    codec = native_codec()
    engine = Evaluation(System("ordinary", "", codec, net, None, "fixture"))
    batch = [
        (codec.encode("Why? 书"), codec.encode("A"), END),
        (codec.encode("English and 汉语"), codec.encode("abc一二三"), END),
    ]
    pairs = vector(engine, batch)
    for (p, w, e), (first, second) in zip(batch, pairs, strict=True):
        assert first == pytest.approx(engine.single_cost(p, w), abs=1e-4)
        assert first + second == pytest.approx(engine.single_cost(p, w + [e]), abs=1e-4)
