import numpy as np
import pytest
import torch
from research.missing_evidence import mask, learning
from research.reading_transfer import corpus
from radial.stream_image_pointer import Page
from equisymbol.context_reader import ContextReader
from radial.stream_attention_transfer import SIDE


def data():
    # First and second copies have different question length but identical page ink.
    keys = torch.tensor(
        [[30, 1, 2, 3, 4, 2, 6, 0], [10, 11, 1, 2, 3, 4, 2, 6], [55, 2, 4, 5, 6, 7, 0, 0]]
    )
    size = torch.tensor([[1, 6], [2, 6], [1, 5]])
    layout = torch.randint(0, 256, (*keys.shape, SIDE), dtype=torch.uint8)
    marks = torch.tensor([[0, 1, 2, 2, 1, 0, 0, 0]], dtype=torch.uint8)
    page = Page(keys, layout, None, size)
    return page, marks


def test_repeats():
    assert mask.area("baaaaZ", [96 + 1]).tolist() == [0, 1, 1, 1, 1, 0]
    with pytest.raises(ValueError):
        mask.area("xx", [96 + 1])
    with pytest.raises(ValueError):
        mask.area("xx", [])


def test_same_picture_and_slot_binding():
    rows = np.array([(0, 0, 1, 6, 0, 1), (0, 7, 2, 6, 1, 1)], dtype=corpus.FORMAT)
    keys = np.array([30, 1, 2, 3, 4, 2, 6, 10, 11, 1, 2, 3, 4, 2, 6], dtype="<u2")
    pairs = np.array([[0, 1]])
    a, index, r = mask.paired_ink(rows, pairs, keys, np.array([96, 193]))
    assert a[0, :6].tolist() == [0, 1, 2, 2, 1, 0] and index == {(0, 1): 0} and r["positions"] == [2, 2]
    with pytest.raises(ValueError):
        mask.paired_ink(rows, pairs, keys, np.array([96, 4 * 96]))
    keys[-1] = 29
    with pytest.raises(ValueError):
        mask.paired_ink(rows, pairs, keys, np.array([96, 193]))


def test_hidden_and_history():
    page, marks = data()
    damaged, query = mask.conceal(page, marks)
    assert damaged.source.tolist() == [[30, 1, 0, 0, 0, 0, 6, 0], [10, 11, 1, 0, 0, 0, 0, 6]]
    assert not damaged.layout.count_nonzero() and query.sum(1).tolist() == [1, 2]
    ids, types, live = mask.intact(page, 1)
    assert ids[0].tolist() == [0, 1, 2, 3, 4, 2, 6, 0, 0, 0, 0, 0]
    assert live.sum() == 8 and types[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 1, 3, 3, 3, 3]
    modified = page.source.clone()
    modified[(modified == 2) | (modified == 3) | (modified == 4)] = 20
    changed = page._replace(source=modified, layout=255 - page.layout)
    other, _ = mask.conceal(changed, marks)
    assert torch.equal(other.source, damaged.source) and torch.equal(other.layout, damaged.layout)
    page.source[0, 0] = 25
    assert torch.equal(ids, mask.intact(page, 1)[0])


def test_direction():
    u = torch.randn(4, 256, requires_grad=True)
    v = torch.randn(4, 256, requires_grad=True)
    a = mask.alignment(u, v)
    assert torch.equal(mask.alignment(-u, v), -a)
    assert torch.equal(mask.alignment(0 * u, v), torch.zeros_like(a))
    a.sum().backward()
    assert u.grad.norm() > 0 and v.grad is None
    assert (a.abs() <= 1).all()


@pytest.mark.parametrize("arm", ["early", "missing"])
def test_frozen_state_and_gradient(arm):
    torch.manual_seed(1234)
    page, boards = data()
    bank = torch.randn(56, 384)
    bank[0].zero_()
    model = ContextReader()
    run = learning.CourseModel(model)
    saved = learning.stationary(model)
    start = model.early.weight.detach().clone()
    opt = run.optimizer()
    record = learning.update(
        run, opt, bank, (page, torch.tensor([[96], [193], [0]]), 1), boards, 1, 10, arm
    )
    assert learning.stationary(model) == saved and not torch.equal(start, model.early.weight)
    info = learning.report(record, 1)
    assert info["pairs"] == 1 and (info["mean_predictor_gradient"] > 0) == (arm == "missing")
    assert torch.isfinite(record).all()
    assert not model.encoder.training and all(p.grad is None for p in model.encoder.parameters())
    assert set(model.state_dict()) == set(ContextReader().state_dict())
