"""The same full, noncausal character law for every training arm."""

import numpy as np
import torch
from torch.nn import functional as F
from radial.stream_reading_layer import MODES, Layer, FEATURES, CENTRAL
from research.stream_reading_batches import buckets, describe, Sequence
from research.train_stream_reading_layer import loss_on_batch
from research.stream_reading_loss import objective


def test_every_position_reached_once():
    arr = np.zeros(500, dtype=[("n", "<u2")])
    arr["n"] = np.arange(500) % 192 + 1
    seq = buckets(arr, True)
    m = describe(arr, seq)
    assert m["cells"] == int(arr["n"].sum())
    assert m == describe(arr, buckets(arr, True))


def test_label_masking():
    a = object.__new__(Sequence)
    a.device = torch.device("cpu")
    a.location = torch.tensor([[0, 3], [3, 4]])
    a.corpus = torch.tensor([4, 8, 65535, 5, 0, 1, 0])
    target, read = a.read(5, np.array([1, 0]))
    assert target.tolist() == [[5, 0, 1, 0, -100], [4, 8, -100, -100, -100]]
    assert read.tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]


def test_loss_and_parameter_updates():
    torch.manual_seed(837)
    bank = F.normalize(torch.randn((1318, CENTRAL)), dim=-1)
    x = torch.randn(3, 7, FEATURES)
    keep = torch.arange(7)[None, :] < torch.tensor([2, 4, 7])[:, None]
    target = torch.randint(1318, (3, 7)).masked_fill(~keep, -100)
    alone = torch.randn(5, 1, FEATURES)
    labels = torch.cat([target.flatten(), torch.randint(1318, (5,))])
    for mode in MODES:
        net = Layer(len(bank), mode, training_projection=True).train()
        teacher = bank if mode == "mentor" else None
        loss, stat, trace = loss_on_batch(net, (x, keep, alone, labels, None), bank, teacher)
        logits = torch.cat([net(x, bank, keep).flatten(0, 1), net(alone, bank)[:, 0]])
        torch.testing.assert_close(loss - 0.2 * stat[1] / stat[3], F.cross_entropy(logits, labels))
        assert int(stat[2]) == int(logits.argmax(1).eq(labels).sum()) and int(stat[3]) == 18
        assert (float(stat[1]) > 0) == (mode == "mentor") and trace is None
        opt = torch.optim.AdamW(net.parameters())
        loss.backward()
        w = net.head.weight.detach().clone()
        opt.step()
        assert not torch.equal(w, net.head.weight)
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())


def test_position_gradients_ignore_disallowed_targets():
    net = Layer(1305, "field")
    bank = F.normalize(torch.randn(1305, CENTRAL))
    h = torch.randn(5, 192, requires_grad=True)
    loss, summary = objective(net, h, bank[:5], bank, torch.tensor([77, 99, -100, 517, -100]))
    loss.backward()
    assert torch.count_nonzero(h.grad[[2, 4]]) == 0 and int(summary[-1]) == 3
