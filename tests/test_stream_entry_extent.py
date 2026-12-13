import torch
import pytest
import numpy as np
from research import train_stream_extent as fit
from radial.stream_entry_extent import Conditional, SHORT, proposals
from radial.stream_entry_vision import BINS, Locator, proposals as original, parameters
from research.stream_legend import sha


def test_initialization():
    torch.manual_seed(74819)
    plain = Locator().eval()
    torch.manual_seed(74819)
    duo = Conditional().eval()
    assert parameters(duo) - parameters(plain) == 645
    with torch.no_grad():
        x = torch.rand(2, 1, 1024, 640)
        logits, box = plain(x)
        z, c, j, s = duo.branches(x)
        assert torch.equal(z, logits) and torch.equal(box, c)
        assert j.shape == (2, BINS) and s.shape == (2, BINS, 4)
        duo.extent.weight.zero_()
        for value in (-1, 1):
            duo.extent.bias[0] = value
            peak, b = duo(x)
            assert torch.equal(peak, z) and torch.equal(b[:, :, :4], c[:, :, :4])
            expected = c[:, :, 4:] if value < 0 else duo.branches(x)[-1]
            assert torch.equal(b[:, :, 4:], expected)


def test_training_attachment():
    model = Conditional()
    logits = torch.full((1, BINS), -0.5, requires_grad=True)
    short = torch.zeros((1, BINS), requires_grad=True)
    a = torch.full((1, BINS, 8), 0.5, requires_grad=True)
    b = torch.full((1, BINS, 4), 0.1, requires_grad=True)
    truth = torch.tensor(
        [
            [
                [0.1, 0.2, 0.2, 0.25, 0.26, 0.2, 0.66, 0.2 + SHORT * 0.8],
                [0.1, 0.6, 0.2, 0.64, 0.26, 0.6, 0.75, 0.6 + SHORT * 1.2],
            ]
        ]
    )
    loss, sub = fit.conditional_loss(model, (logits, a, short, b), truth)
    assert torch.isfinite(loss) and torch.all(sub > 0)
    loss.backward()
    idx = torch.where(short.grad[0] != 0)[0]
    left, right = idx
    assert short.grad[0, left] < 0 < short.grad[0, right]
    assert a.grad[0, left, :4].abs().sum() > 0 and a.grad[0, right, 4:].abs().sum() > 0
    assert a.grad[0, left, 4:].abs().sum() == 0
    assert b.grad[0, left].abs().sum() > 0 and b.grad[0, right].abs().sum() == 0


def test_exact_proposals():
    box = torch.tensor(
        [[0.1, 0.2, 0.2, 0.25, 0.26, 0.2, 0.66, 0.222], [0.1, 0.6, 0.2, 0.64, 0.26, 0.6, 0.75, 0.63]]
    )
    edges = torch.zeros(BINS, 8)
    edges[[40, 100]] = box
    logits = torch.full((BINS,), -20.0)
    logits[40], logits[100] = 0.2, -5.0
    assert proposals(logits, edges) == original(logits, edges)
    assert len(proposals(logits, edges)) == 1
    assert len(proposals(logits, edges, threshold=0.001)) == 2


def test_ordered_and_guarded(tmp_path):
    f = tmp_path / "ar.npy"
    np.save(f, np.arange(18).reshape(6, 3))
    value = sha(f)
    assert fit.tensor(f, [4, 2], value, "cpu").tolist() == [[12, 13, 14], [6, 7, 8]]
    for ids in ([], [1, -1], [0, 0], [6]):
        with pytest.raises(ValueError):
            fit.tensor(f, ids, value, "cpu")
    with open(f, "ab") as handle:
        handle.write(b"more")
    with pytest.raises(ValueError, match="Damaged"):
        fit.tensor(f, [3], value, "cpu")


def test_zero_box_page_has_no_regression():
    m = Conditional().train()
    page = torch.zeros(1, 1, 1024, 640)
    logits, xy, a, b = m.branches(page)
    loss, terms = fit.conditional_loss(m, (logits, xy, a, b), torch.full((1, 2, 8), -1.0))
    loss.backward()
    assert terms[0] > 0 and terms[1] == terms[2] == 0
    assert all(torch.isfinite(v.grad).all() for v in m.parameters())
