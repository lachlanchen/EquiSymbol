import pytest
import torch
from torch.nn import functional as F
from test_visual_dialogue_learn import sample
from test_visual_trace import tiny
from equisymbol.visual_dialogue import network as n, prompt
from research.reading_ahead import forecast as f, fit
from research.visual_dialogue import learn


def test_no_false_negatives():
    keys, indices = f.answers(
        [{"y": [10, prompt.END]}, {"y": [10, 20, prompt.END]}, {"y": [10, prompt.END]}]
    )
    assert keys == ((10,), (10, 20)) and indices == [0, 1, 0]
    bank = torch.eye(3, requires_grad=True)
    p = torch.ones(3, 3, requires_grad=True)
    loss, _ = f.partial_loss(p, bank, indices, 0)
    assert loss.item() == pytest.approx(3 * torch.log(torch.tensor(2.0)).item())
    loss.backward()
    assert bank.grad is None
    assert p.grad[0, 0] < 0 and torch.equal(p.grad[0], p.grad[2])
    same, _ = f.partial_loss(p.detach(), bank, [0] * 3, 0)
    assert same.item() == 0.0
    for key in ([], [prompt.END], [prompt.PAD, prompt.END], [10]):
        with pytest.raises(ValueError):
            f.answers([{"y": key}])


def test_repeated_targets_are_counted_in_centering():
    bank, stats = f.targets(torch.eye(2), [0, 1, 1, 1], "cpu")
    torch.testing.assert_close(bank[0], -bank[1])
    assert stats["max_centered_norm"] == pytest.approx(3 * stats["min_centered_norm"])
    with pytest.raises(ArithmeticError):
        f.targets(torch.ones(2, 2), [0, 1], "cpu")


def test_all_microbatches_share_one_normalizer():
    torch.manual_seed(11)
    inds = [3, 6, 3, 0, 0, 5, 2, 4, 1, 4, 6, 1, 0, 0, 2, 1]
    keys = F.normalize(torch.randn(7, 19), dim=-1)
    h = torch.randn(16, 19, requires_grad=True)
    predicted = F.normalize(h, dim=-1)
    whole = F.cross_entropy(
        (predicted @ keys.T) / 0.07, torch.tensor(inds), reduction="sum"
    )
    pieces = sum(
        f.partial_loss(predicted[j:k], keys, inds, j)[0]
        for j, k in [(0, 4), (4, 6), (6, 16)]
    )
    torch.testing.assert_close(pieces, whole)
    torch.testing.assert_close(
        torch.autograd.grad(pieces, h, retain_graph=True)[0],
        torch.autograd.grad(whole, h)[0],
    )
    with pytest.raises(ValueError):
        f.partial_loss(predicted, keys, inds, 1)


def test_real_transformer_boundaries_and_changed_updates(monkeypatch):
    trunk = tiny()
    cls = n.Update
    monkeypatch.setattr(
        n, "Update", lambda trunk, rank: cls(trunk, blocks=2, rank=rank)
    )
    monkeypatch.setattr(n, "cut_index", lambda *_: 1)
    cache = sample()
    data = cache.turns
    keys, indices = f.answers(data)
    bank, stats = f.encode(trunk, keys, indices, positions=32)
    assert stats["distinct"] == 16 and stats["batches"] == 4
    vectors = f.isolated(trunk, keys)
    # Compare with one symbol sequence at a time, beginning at position zero.
    singles = torch.cat([f.isolated(trunk, [k]) for k in keys])
    torch.testing.assert_close(vectors, singles, rtol=1e-5, atol=1e-6)
    assert not bank.requires_grad
    initial = []
    terminal = []
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    z = [(g, learn.freeze(trunk, cache, g, blocks=2)) for g in groups]
    for arm in f.ARMS:
        model = f.Learner(trunk, arm)
        initial.append(learn.digest(model.reader.state_dict()))
        row = model.step(trunk, model.optimizer(), z, 1, bank, indices)
        terminal.append(learn.digest(model.reader.state_dict()))
        assert row["norm"] > 0 and (row["contrast"] > 0) == (arm == "forecast")
        assert all(t.grad is None for t in trunk.parameters())
        assert fit.boundary_test(trunk, model, cache, groups[0])["changed"] > 0
    assert len(set(initial)) == 1 and len(set(terminal + initial)) == 3


def test_forecast_pair_certificate():
    bank = torch.eye(3)
    parts = []
    order = [0, 1, 1, 1, 2, 0, 2, 1]
    for i, pred in [(0, [0, 1]), (2, [0, 1, 0, 2]), (6, [0, 0])]:
        f.partial_loss(bank[pred], bank, order, i, parts)
    check = f.binding(parts)
    assert (
        check["positive"],
        check["negative"],
        check["tied"],
        check["same_pairs"],
    ) == (1, 1, 1, 1)
    assert check["above_quarter"] == 1
    assert check["total_margin"] == pytest.approx(0.0)
