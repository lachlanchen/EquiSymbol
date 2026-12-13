"""An absent glyph cannot earn credit, even when both addresses are unavailable."""

import numpy as np
import torch
from research.stream_reading_batches import Sequence, N
from research.choose_stream_reading_layer import select, counts, evaluate, UNK, NAMES


def decision(t):
    return select(dict(zip(NAMES, [dict(correct=k, total=4000) for k in t], strict=True)))


def test_tolerance_and_teacher_are_separate():
    assert decision((104, 750, 740, 740))["preference"] == "field"
    assert decision((104, 750, 739, 735))["preference"] == "dense"
    assert decision((104, 750, 739, 740))["preference"] == "mentor"
    assert not decision((750, 750, 749, 750))["any_improvement"]


def test_denominator_and_missing():
    letters = " IIl~"
    gold = np.array([1, 2, UNK, 4, 3])
    pred = np.array([1, 1, UNK, UNK, 3])
    alias = np.zeros(65536, bool)
    alias[1:3] = True
    stat = counts(
        pred,
        np.array([1, 0.5, -1, -1, 1]),
        np.array([0, 1, -1, -1, 0]),
        gold,
        np.array([0, 2, 4]),
        letters,
        alias,
    )
    assert (stat["total"], stat["readable"], stat["correct"]) == (5, 3, 2)
    assert (stat["pieces"], stat["covered"], stat["complete"]) == (3, 2, 1)
    assert stat["collision"] == {"total": 2, "correct": 1}


def test_source_order_after_bucketing():
    a = object.__new__(Sequence)
    a.device = torch.device("cpu")
    a.location = torch.tensor([[0, 2], [2, 4]])
    a.corpus = torch.tensor([4, 1, 1, UNK, 9, 8])
    a.plan = [(4, np.array([1, 0]))]
    table = dict(indices=torch.tensor([1, 4, 8]), measurements=torch.randn(3, 384))
    test = torch.zeros(N, 128)
    test[table["indices"]] = table["measurements"][:, :128]
    results, _ = evaluate(a, None, table, test)
    assert results[0].tolist() == [4, 1, 1, UNK, UNK, 8]
