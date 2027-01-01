from dataclasses import replace
import numpy as np
import pytest
import torch

from equisymbol.following_ink import model, write, runs
from research.following_ink import batches, preflight


def sample():
    torch.manual_seed(146)
    net = model.Writer(model.Shape(128, 24, 32, 2, 4, 2, 8, 12, 100, 64)).double()
    enc = torch.tensor([[17, 21, 22, 18, 2, 3, 4], [44, 18, 31, 32, 33, 0, 0]])
    keys = torch.tensor([[2, 4096 + 3, 8192 + 4], [0, 0, 0]])
    choose = torch.tensor([[3, 4, 5, 6], [1, 2, 3, 4]])
    return net, enc, keys, choose


def test_all_routes_sum_and_absent():
    net, x, keys, read = sample()
    out = net(x, keys, read)
    plain, full = out.masses()
    targets = torch.tensor([[2, 4, 37, 1], [6, 7, 40, 8]])
    gold = -full.gather(2, targets[:, :, None] - 1).log().mean()
    loss, _ = out.nll(targets)
    torch.testing.assert_close(full[1], plain[1])
    torch.testing.assert_close(gold, loss)
    torch.testing.assert_close(full.sum(-1), torch.ones_like(full[:, :, 0]))
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
    assert preflight.derivative() < 1e-6


def test_repeated_ink_can_beat_best_address_and_stop_is_distinct():
    # Individual copy positions have weights 0.3, 0.4 and 0.3.
    # The repeated mark wins. The generator alone favors a stop.
    src = model.Source(torch.tensor([[2, 3, 2]]), None, None, torch.tensor([True]))
    law = model.Decisions(
        torch.tensor([[[1.0, 0.0, 0.0]]]),
        torch.tensor([[5.0]]),
        torch.tensor([[[0.3, 0.4, 0.3]]]).log(),
        src,
    )
    plain, full = law.masses()
    assert int(plain.argmax()) == 0 and int(full.argmax()) == 1
    assert float(full[0, 0, 0]) < 0.01
    assert int(law.positions.argmax()) == 1


def test_padding_cache_and_autoregression():
    net, x, keys, select = sample()
    n = select[:, 0] + 1
    ids = x[:, :4].clone()
    ids[1, 2:] = 0
    page, step = write.start(net, ids, keys, n)
    dense = net(x, keys, select)
    for j in range(4):
        torch.testing.assert_close(
            step.logits[:, 0], dense.logits[:, j], rtol=1e-11, atol=1e-11
        )
        if j < 3:
            page, step = write.append(net, page, x.gather(1, n[:, None] + j))
    x[0, 4:] = 9
    changed = net(x, keys, select)
    torch.testing.assert_close(changed.logits[:, 0], dense.logits[:, 0])
    assert not torch.allclose(changed.logits[:, 1:], dense.logits[:, 1:])
    assert not torch.allclose(
        dense.masses()[1][0],
        replace(dense, mix=torch.zeros_like(dense.mix)).masses()[1][0],
    )


def test_no_gold_leakage_or_adjacent_row():
    table = np.array([11, 12, 13, 14, 3, 4, 1, 2, 4099, 9, 10, 6, 1, 6], dtype=np.int32)
    rows = np.array([(1, 0, 4, 3, 2, 0), (2, 9, 2, 2, 1, 0)], dtype=np.int32)
    sent, marks, steps, answers = batches.feed(table, rows, 8, 3, 2, "cpu")
    assert sent.tolist() == [[11, 12, 13, 14, 3, 4, 0, 0], [9, 10, 6, 0, 0, 0, 0, 0]]
    assert steps.tolist() == [[3, 4, 5], [1, 2, 0]]
    assert marks.tolist() == [[2, 4099], [6, 0]]
    assert answers.tolist() == [[3, 4, 1], [6, 1, 0]]


def test_coverage():
    length = 2147
    r = np.random.default_rng(123).integers(1, 64, (length, 6), dtype=np.int32)
    r[:, 0] = np.arange(length)
    o, g = batches.schedule(r, 2048)
    assert len(o) == length - 3 and np.all(o % 1024 != 0)
    assert g[:, 0].sum() == len(o) and max(g[:, 0] * g[:, 1]) <= 2048
    assert len(list(batches.values(r, o, g))) == len(g)
    p, _ = batches.schedule(r, 2048, False)
    assert sorted(p.tolist()) == [0, 1024, 2048]


def test_long_reader():
    class Identity:
        def encode(self, s):
            return s, None

        def unpack(self, s):
            return s

    letters = b"Read this. " + b"a" * 317 + b" Page!" * 800
    windows = list(runs.fields(letters, Identity()))
    assert max(r - left for left, r in windows) <= 96 and len(windows) > 24
    assert b"".join(letters[left:r] for left, r in windows).replace(
        b" ", b""
    ) == letters.replace(b" ", b"")
    with pytest.raises(ValueError):
        list(runs.fields(b"\n", Identity()))
