import numpy as np
import torch
from equisymbol.document_eye import neighbors as n, observe
from research.reading_neighbors import population, learning as m


def test_first_image_and_no_annotation_substitutions():
    rows = [
        dict(sha="x", seen=1),
        dict(sha="z", seen=0),
        dict(sha="x", seen=3),
        dict(sha="a", seen=2),
    ]
    assert list(population.unique(rows)) == [rows[0], rows[3]]
    size = np.arange(3, 8193, 11)
    plan = m.schedule(size)
    assert plan == m.schedule(size)
    for e in range(6):
        page = [j for epoch, ids in plan if e == epoch for j in ids]
        assert sorted(page) == list(range(len(size)))
    for _, ids in plan:
        assert len(ids) * ((max(size[ids]) + 7) // 8 * 8) <= m.SITES
    assert abs(m.rate(100, 100) - m.RATE * 0.05) < 1e-10 and m.rate(5, 100) == m.RATE


def test_gradient_equal_to_enumerating_repeated_draws():
    torch.manual_seed(89)
    net = n.Context(11, 12)
    directions = torch.randn(21, 11)
    obs = torch.rand(1, 5, observe.CHANNELS)
    obs[..., :5] = torch.arange(5)
    obs[..., 5:10] = obs[..., 5:10].softmax(-1)
    obs[0, 2, :5] = torch.tensor([-1.0, -1.0, 1.0, -1.0, -1.0])
    valid = torch.tensor([[True, True, True, True, False]])
    labels = torch.tensor([[1, 5, -1, 3, -1]])
    draws = torch.tensor([1, 1, 5, 3, 3, 1, 3])
    total, facts = m.objectives(net, directions, obs, valid, labels, draws)
    assert facts[3:7].tolist() == [4, 3, 2, 0]
    _, contexts, bank = net(obs, valid, directions)
    sample, choice = [], []
    for j in (0, 1, 3):
        t = labels[0, j].item()
        scores = (bank @ contexts[0, j]).double().exp()
        sample.append(-torch.log(scores[t] / (scores[t] + scores[draws].sum())))
        if t < 5:
            weighted = obs[0, j, 5:10] * scores[:5]
            choice.append(-torch.log(weighted[t] / weighted.sum()))
    check = sum(sample) / len(sample) + sum(choice) / len(choice)
    torch.testing.assert_close(total.double(), check, rtol=2e-6, atol=4e-6)
    g1 = torch.autograd.grad(total, list(net.parameters()))
    g2 = torch.autograd.grad(check, list(net.parameters()))
    for d, e in zip(g1, g2):
        torch.testing.assert_close(d, e, rtol=4e-5, atol=3e-5)


def test_empty_losses_are_safe():
    torch.manual_seed(89)
    net = n.Context(11, 12)
    prior = torch.randn(35, 11)
    single = torch.tensor(observe.sharp([-1, 3]))[None]
    val, _ = m.objectives(
        net,
        prior,
        single,
        torch.ones(1, 2, dtype=torch.bool),
        torch.full((1, 2), -1),
        torch.tensor([1, 3]),
    )
    assert val.item() == 0
    val.backward()
    assert all((v.grad == 0).all() for v in net.parameters())
