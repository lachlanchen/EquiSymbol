"""The auxiliary path agrees on both prints and ends before deployment."""

import pytest
import torch
import numpy as np
from copy import deepcopy
from research import train_ilm_mentor as t
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page


def mini():
    torch.manual_seed(901)
    torch.set_num_threads(1)
    page = Page(
        torch.arange(1, 4 * 23 + 1).view(4, 23),
        torch.randint(256, (4, 23, 18), dtype=torch.uint8),
        None,
        torch.tensor([[3, 17], [3, 17], [4, 7], [4, 7]]),
    )
    roster = np.array([(3, 17), (3, 17), (4, 7), (4, 7)], dtype=[("question", "i4"), ("page", "i4")])
    return page, roster


def cache():
    page, roster = mini()
    values = np.arange(24 * 64, dtype="f2").reshape(24, 64) / 100
    handle = t.Aligned.__new__(t.Aligned)
    handle.load(np.array([7, 0]), roster, values, "cpu")
    return page, handle


def test_pair():
    page, h = cache()
    z = h.batch(np.arange(4), page)
    assert z.shape == (4, 23, 64) and torch.equal(z[::2], z[1::2])
    assert torch.equal(z[0, 3:20], h.values[7:]) and torch.equal(z[2, 4:11], h.values[:7])
    assert not z[:, :3].count_nonzero() and not z[:, 20:].count_nonzero()
    broken = t.Aligned.__new__(t.Aligned)
    with pytest.raises(ValueError):
        broken.load(np.array([0, 10]), mini()[1], h.values.numpy(), "cpu")


def test_matched():
    page, h = cache()
    z = h.batch(np.arange(4), page)
    labels = torch.full((4, 1), 96 * 5, dtype=torch.long)
    bank = torch.randn(111, 256, requires_grad=False)
    pairs = (page, bank, labels, z)
    x = Selector("shift")
    output = {}
    for mode in t.MODES:
        net, opt = t.prepare(deepcopy(x), "cpu", 99)
        rec = t.update(net, opt, pairs, mode, 99, 1, 14830)
        meta = t.describe(rec, 1)
        assert (
            meta["questions"] == 4
            and meta["pairs"] == 2
            and meta["active"] >= 1
            and meta["masked"] == meta["active"]
        )
        output[mode] = t.tools.signature(net.reader)
        rec = t.update(net, opt, (page, bank, labels, None), mode, 99, 2, 14830)
        assert t.describe(rec, 1)["active"] == 0
    assert len(set(output.values())) == 4
    # A detached mentor must leave the same gradient as the no-auxiliary update.
    net, opt = t.prepare(deepcopy(x), "cpu", 99)
    for group in opt.param_groups:
        group["lr"] = t.earlier.RATE * t.earlier.lesson.step_size(1, 14830)
    opt.zero_grad(set_to_none=True)
    v, _ = t.earlier.objective(net.reader(page, bank), labels, True, True)
    v.backward()
    torch.nn.utils.clip_grad_norm_(net.reader.parameters(), 1.0, foreach=True)
    opt.step()
    assert t.tools.signature(net.reader) == output["detached"]


def test_teacher_batch():
    rows = [[0, 1, 3, [33], [98, 99], [(0, 1), (1, 3)]], [1, 3, 1, [44, 55, 66], [12], [(0, 1)]]]
    z, links, offset = t.mentor.batch(rows, 11, 999)
    assert z.tolist() == [
        [33, 11, 98, 99, 999],
        [44, 55, 66, 11, 12],
        [999, 11, 98, 99, 999],
        [999, 999, 999, 11, 12],
    ]
    assert offset == [2, 4] and links[0].marks == (0, 1, 2)
    assert [r[0] for b in t.mentor.batches(iter(rows)) for r in b] == [1, 0]
