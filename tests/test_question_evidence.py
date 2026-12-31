"""Exercise both mixture orders and the exact boundary of memory reuse."""

import math
import random
from itertools import product
import pytest
import torch

from equisymbol.question_evidence import Evidence, Sources
from equisymbol.question_policy import QuestionPolicy
from research.question_evidence.route import follow, exact_logs


def test_log_path_marginals():
    rng = random.Random(67)
    weights = (2, 3, 5)
    value = Evidence.start(weights)
    a = []
    for i in range(6):
        row = [rng.uniform(-4, 4) for _ in range(4)]
        value = value.see(row)
        a.append(row)
        b = [[math.exp(r[j] - r[0]) for j in (1, 2, 3)] for r in a]
        steady = sum(
            math.prod(o[j] for o in b) / (w / 10) ** i for j, w in enumerate(weights)
        )
        any_path = sum(
            math.prod(o[j] for j, o in zip(path, b, strict=True))
            for path in product(range(3), repeat=len(a))
        )
        assert value.persistent == pytest.approx(math.log(steady))
        assert value.independent == pytest.approx(math.log(any_path))
        assert exact_logs(a, weights) == pytest.approx(
            (value.persistent, value.independent)
        )
        assert value.size == i + 1
        if not i:
            assert value.persistent == value.independent


def test_both_reversals():
    def odds(x, y):
        return (0.0, math.log(x / 2), math.log(y / 4), math.log(y / 4))

    prior = Evidence.start((2, 1, 1))
    x = odds(1.5, 0.25)
    a = prior.see(x).see(x)
    b = prior.see(odds(2, 0.25)).see(odds(0.25, 2))
    assert a.persistent > 0 > a.independent
    assert b.persistent < 0 < b.independent


def test_gold_is_not_an_input():
    torch.manual_seed(17)
    head = Sources().eval()
    torch.manual_seed(17)
    earlier = QuestionPolicy().eval()
    for k, t in head.state_dict().items():
        if not k.startswith("select.4."):
            assert torch.equal(earlier.state_dict()[k], t)
    zeros = torch.zeros((1, 1), dtype=torch.long)
    q = torch.tensor([[201, 19, 0, 8, 63]])
    assert head(zeros, q).shape == (1, 4)
    assert torch.equal(head(zeros, q), head(q, q))
    assert sum(t.numel() for t in head.parameters()) == 530340


def test_reset_after_failed_turn():
    # Displacement cycles inside one domain with a shorter second conversation.
    rows = []
    for i, length in enumerate((5, 2)):
        index = 0
        for turn in range(length):
            failed = i == 0 and turn == 2
            index = 0 if failed else index + 1
            rows.append(
                dict(
                    panel="en",
                    i=i,
                    turn=turn,
                    index=index or None,
                    missing=failed,
                    logits=[0.0] * 4 if failed else [10.0 - 20 * i, 0.0, 0.0, 0.0],
                )
            )

    def swap(by):
        return {k: (k[0], 1 - k[1]) for k in by}

    decisions = list(follow(rows, (1, 2, 3), swap))
    assert (
        decisions[0]["balanced"]
        == decisions[3]["balanced"]
        == dict(motion=True, entered=True)
    )
    assert decisions[1]["balanced"] == dict(motion=True, entered=False)
    assert decisions[2]["other"] is None
    assert decisions[-1]["other"]["motion"]
    assert not decisions[-1]["balanced"]["motion"]


def test_stable_and_extreme_inputs():
    p = Evidence.start([1.0, 2.0, 3.0])
    q = p.see([0.5, -1.0, 1000.0, -2000.0])
    assert math.isfinite(q.persistent)
    assert p.see([500.5, 499.0, 1500.0, -1500.0]) == q
    with pytest.raises(ValueError):
        p.see([float("nan"), 1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        Evidence.start((1, 2, 0))
