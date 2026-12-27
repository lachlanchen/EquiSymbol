import numpy as np
import torch
from torch.nn import functional as F
from research.reading_cycle import fit


def test_cover_all_prior_sources_and_every_new_course():
    book = np.zeros((1605, 7), np.int64)
    book[:, 3] = np.arange(len(book)) % 50
    options = [dict(widths=[i % 51 + 1, 3, 4, 2, 3, 4]) for i in range(775)]
    logic = options[:547]
    sides = list(fit.course(book, options, logic))
    assert len(sides) == 3
    stack = {"span": [], "option": []}
    for pass_no, terms in enumerate(sides):
        active = []
        for name, (e, ix, *_) in terms:
            if name == "logic":
                active.extend(ix.tolist())
                assert e == pass_no
            else:
                stack[name].extend(ix.tolist())
                assert e == 0
        assert sorted(active) == list(range(len(logic)))
    assert sorted(stack["span"]) == list(range(len(book)))
    assert sorted(stack["option"]) == list(range(len(options)))


def test_same_labels_and_no_update_from_missing_teacher(monkeypatch):
    monkeypatch.setattr(fit.network, "score", lambda net, x, layout: net)
    z = torch.tensor([[0.0, 1.0, 2.0, 3.0], [-2.0, 1.0, -0.5, 0.0]], requires_grad=True)
    labels = torch.tensor([3, 0])
    gold = F.cross_entropy(z, labels)
    logits = torch.tensor([[0.0, 1.0, 2.0, -1.0], [2.0, 3.0, 1.0, 0.0]])
    loss = F.kl_div(
        (z[0] / 2).log_softmax(-1), (logits[1] / 2).softmax(-1), reduction="sum"
    )
    expected = torch.autograd.grad(gold + loss / 2, z)[0]
    stats = fit.choice(z, None, None, labels, 2, logits, [1, 0])
    torch.testing.assert_close(z.grad, expected)
    torch.testing.assert_close(stats[1], loss.detach())


def test_shared_fraction_is_deterministic():
    assert fit.mix(dict(span=[8, 2], option=[9], logic=[6, 4, 3])) == [
        ("logic", 6),
        ("span", 8),
        ("logic", 4),
        ("span", 2),
        ("option", 9),
        ("logic", 3),
    ]
