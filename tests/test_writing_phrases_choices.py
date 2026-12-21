"""Check supplied answer authentication including unsupported menus."""

import numpy as np
import pytest
import torch
from research.writing_phrases import choices as o, seal
from equisymbol.visual_dialogue import phrase_writer as p


def test_mixture_and_empty_menu():
    torch.manual_seed(7)
    shape = p.Shape(width=16, heads=2, hidden=24, side=4, classes=4, blocks=1)
    net = p.Writer(3, shape).eval()
    book = p.Book(
        np.zeros((5, 4, 4), np.uint8),
        [[1, 1, 1, 1], [2, 3, 1, 1], [4, 2, 1, 1]],
        4,
        "cpu",
    )
    idx = np.full((3, 10, 4), 5, dtype=int)
    idx[0, 0:3] = book.words.numpy()
    idx[0, 3] = 2
    idx[1] = 1
    slots = np.full((3, 10), -1, dtype=int)
    slots[0, :3] = np.arange(3)
    slots[1] = 0
    fields = np.zeros((3, 64), dtype=np.int64)
    log, predicted, weights = o.score(net, book, fields, idx, slots, 2)
    assert predicted.shape == (3, 4, 4)
    support = (idx < 4).all(-1)
    keys = o.choice(log)
    assert not keys[1:].any()
    assert o.stats(log)["mixture"] == {"all_zero": 1, "tied": 2}
    assert seal.validate(log, keys, support, slots >= 0, weights) < 1e-12
    keys[2, 2] = 1
    with pytest.raises(ValueError, match="tie"):
        seal.validate(log, keys, support, slots >= 0, weights)
    keys[2, 2] = 0
    log[0, 3, 0] -= 0.01
    with pytest.raises(ValueError, match="factor"):
        seal.validate(log, keys, support, slots >= 0, weights)
    log[0, 0, 2] = -3
    with pytest.raises(ValueError, match="support"):
        seal.validate(log, keys, support, slots >= 0, weights)


def test_choice_ink_recognition():
    labels = np.asarray(["", "水", "人", "和", "天"])
    marks = o.image_ids(np.array([["水人和天", "小小小鸟", "天和小小"]]), labels, 1)
    assert marks.tolist() == [[[1, 2, 3, 4], [5, 5, 5, 6], [4, 3, 5, 5]]]
