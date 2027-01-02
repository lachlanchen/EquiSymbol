"""Small deterministic comparisons for the phrase writer."""

import itertools
from types import SimpleNamespace as Namespace
import numpy as np
import pytest
import torch

from equisymbol.following_ink.model import Shape
from equisymbol.phrase_ink import write, model, alphabet
from research.phrase_ink import learn, course


def toy():
    torch.manual_seed(153)
    shape = Shape(
        26,
        width=16,
        hidden=24,
        layers=4,
        heads=2,
        kv=1,
        head=8,
        choices=19,
        max_steps=160,
    )
    net = model.Reader(shape, rank=2)
    net.reset_delta()
    return net


def test_groups_change_winner_and_end_has_priority():
    paths = ((), (7,), (2, 4), (2, 6), (2,))
    groups = write.Branches(paths)
    weights = np.array([1, 8, 6, 6, 3])
    assert groups.decide(np.log(weights), 3, "run")[0] == 1
    assert groups.decide(np.log(weights), 3, "mark")[0] == 2
    assert groups.decide(np.log(weights), 1, "mark")[0] == 1
    assert groups.grouped(np.array([12.0, 12.0, 1.0, 1.0, 10.0])) == 0
    assert groups.grouped(np.array([1.0, 5.0, 10.0, 9.0, 10.0])) == 4
    with pytest.raises(FloatingPointError):
        groups.decide(weights * np.nan, 2, "mark")


def test_all_prefix_decisions_match_direct_sums():
    paths = tuple(k for j in range(5) for k in itertools.product(range(2, 5), repeat=j))
    b = write.Branches(paths)
    rng = np.random.default_rng(23)
    for _ in range(180):
        w = rng.integers(1, 11, size=len(paths))
        names = list(range(len(paths)))
        j = 0
        while len(names) > 1:
            options = {}
            for i in names:
                k = paths[i][j] if len(paths[i]) > j else 0
                options.setdefault(k, []).append(i)
            names = min(
                options.items(), key=lambda v: (-sum(w[i] for i in v[1]), v[0])
            )[1]
            j += 1
        assert b.grouped(w) == names[0]


def test_cache_survives_padding_and_has_a_real_gradient():
    net = toy()
    a = [(2, 4, 9), (8, 7, 3, 5)]
    with torch.no_grad():
        pre, s = write.begin(net, a)
        net.enable(False)
        same, _ = write.begin(net, a)
        assert torch.equal(pre, same)
        net.enable(True)
        result, s = write.after(net, s, [5, 2])
        for i, row in enumerate([a[0] + (5,), a[1] + (2,)]):
            direct, _ = write.begin(net, [row])
            torch.testing.assert_close(result[i], direct[0])
    status = learn.signature(net)
    opt = learn.optimizer(net)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        net(torch.tensor([a[1]]), torch.tensor([1, 2])).abs().sum().backward()
        opt.step()
    assert learn.signature(net) != status
    assert all(
        v.grad is None
        if not v.requires_grad
        else v.grad is not None and v.grad.norm() > 0
        for v in net.parameters()
    )
    saved = net.delta_state()
    other = toy()
    other.load_delta(saved)
    assert torch.equal(write.begin(net, a)[0], write.begin(other, a)[0])
    with pytest.raises(ValueError):
        other.load_delta(dict(bad=0))


def test_target_positions_include_stop_and_exclude_padding():
    data = np.asarray([6, 7, 4, 0, 10, 14, 3, 9, 12, 0], dtype=np.int32)
    ix = np.asarray([[1, 0, 2, 2, 5, 0], [2, 4, 3, 3, 7, 2]], dtype=np.int32)
    x, y, z = learn.pack(data, ix, 8, 3, 7, device="cpu")
    assert x.tolist() == [[6, 7, 4, 0, 0, 0, 0, 0], [10, 14, 3, 9, 12, 0, 0, 0]]
    assert y.tolist() == [1, 2, 10, 11, 12]
    assert z.tolist() == [4, 0, 9, 12, 0]


def test_reentry_has_a_distinct_action_trace_for_the_same_picture():
    abc = object.__new__(alphabet.Alphabet)
    abc.paths = ((), (2, 3), (2,), (3,))
    abc.indices = {v: k for k, v in enumerate(abc.paths)}
    abc.count = len(abc.paths)
    ink = Namespace(
        reopen=lambda b: list(b), mark=lambda i: i * 10, address=lambda s: s // 10
    )
    assert abc.recover(ink, bytes([2, 3]), [2]) == [1]
    assert abc.recover(ink, bytes([2, 3]), [1, 1]) == [2, 3]
    assert abc.feedback(ink, 1) == (1, (2, 3))
    assert list(course.longest(abc, [2, 3, 2])) == [1, 2]
    with pytest.raises(ValueError):
        abc.recover(ink, bytes([2, 3]), [1])
    with pytest.raises(ValueError):
        abc.recover(ink, bytes([2, 3]), [3])
