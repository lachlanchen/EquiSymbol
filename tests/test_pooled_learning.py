"""Visual reconstruction, offset control, sketch addressing and semantic loss geometry."""

import numpy as np
import torch
from torch.nn import functional as F

from equisymbol.pooled_reader import Grouping, Page, STRIDE, LOCAL
from research.pooled_reader import learning as learn, index
from research.stream_visual_pretraining import Task, HIDDEN, KNOWN
from radial.stream_visual_encoder import MASK, Painter, Configuration


def example(length=35):
    x = torch.rand((21, 256))
    ids = torch.randint(1, 21, (4, length))
    layout = torch.randint(0, 256, (4, length, 18), dtype=torch.uint8)
    sizes = torch.tensor([[3, length - 5], [3, length - 5], [15, length - 15], [15, length - 15]])
    page = Page(ids, layout, None, sizes)
    gold = torch.tensor([[19 * 96, 20 * 96]] * 4)
    return page, x, gold, True


def test_codes_and_displacement():
    torch.manual_seed(55884)
    raw = torch.randn(4, 20, 128)
    sizes = torch.tensor([[4, 12], [1, 2], [3, 17], [3, 17]])
    raw[0, :4] = raw[0, :1].clone()
    a, m = learn.target_codes(raw, sizes, False)
    b, n = learn.target_codes(raw, sizes, True)
    assert not m[0, :4].any() and m[1, 0] == 0
    assert n[1].sum() == 1
    for i, (q, p) in enumerate(sizes.tolist()):
        assert not n[i, q + p :].any() and not m[i, q + p :].any()
        assert not a[i, q + p :].any() and not b[i, q + p :].any()
        for start, width in ((0, q), (q, p)):
            s = slice(start, start + width)
            torch.testing.assert_close(b[i, s], a[i, s].roll(-(width // 2), 0))
            torch.testing.assert_close(n[i, s], m[i, s].roll(-(width // 2), 0))


def test_weighted_cosine_and_grouping_derivatives():
    torch.manual_seed(104)
    x = torch.randn(4, 33, LOCAL)
    layer = Grouping()
    torch.nn.init.normal_(layer.choice.weight, std=0.1)
    sizes = torch.tensor([[4, 19], [5, 16], [1, 32], [10, 21]])
    live = torch.arange(33)[None] < sizes.sum(1, keepdim=True)
    plan = layer(x, live, sizes[:, 0], False)
    y = torch.randn(4, plan.live.size(1), 128, requires_grad=True)
    raw = torch.randn(4, 33, 128)
    target, mass = learn.target_codes(raw, sizes, False)
    loss, stats = learn.forecast(y, target, mass, plan)
    # Independent explicit enumeration over every valid mark-to-site relationship.
    direct = 0.0
    optimum = 0.0
    for i, (q, p) in enumerate(sizes.tolist()):
        cache = torch.zeros_like(y[i])
        for j in range(q + p):
            home, k = divmod(j + (-q) % STRIDE, STRIDE)
            for m, w in enumerate(plan.weights[i, home, k]):
                if w != 0:
                    out = y[i, home + m - 1]
                    direct = direct + w * mass[i, j] * (
                        1 - F.cosine_similarity(out, target[i, j], dim=-1)
                    )
                    cache[home + m - 1] += w.detach() * mass[i, j] * target[i, j]
        optimum += cache.norm(dim=-1).sum()
    torch.testing.assert_close(direct / mass.sum(), loss)
    torch.testing.assert_close(stats[1].float(), mass.sum() - optimum)
    assert stats[1] > 0 and stats[2] > 0
    assert abs(float(stats[1] + stats[2] - stats[3])) < 1e-5
    g = torch.autograd.grad(loss, (y, layer.choice.weight), retain_graph=True)
    h = torch.autograd.grad(direct / mass.sum(), (y, layer.choice.weight))
    for i in range(2):
        torch.testing.assert_close(g[i], h[i], atol=2e-6, rtol=3e-5)


def test_training_cache_normalizes_row_numbers_and_prints():
    rows = np.array([(0, 7, 0, 6, 0, 8, 3, 2, 3), (2, 0, 6, 7, 8, 18, 5, 1, 5)], dtype=index.DTYPE)
    direction = torch.arange(13)[:, None].expand(-1, 128).contiguous().to(torch.int8)
    keys = torch.tensor(
        [0, 0, 1, 3, 4, 4, 4, 5] + [6] * 5 + [8] * 3 + [9] * 3 + [10] * 3 + [11] * 3 + [12],
        dtype=torch.int32,
    )
    cache = learn.Sketches(rows, direction, keys, "cpu")
    for tag, ids, sizes in [("en", [7], [[3, 5]]), ("new", [0], [[5, 13]] * 2)]:
        p = Page(torch.zeros(len(sizes), 19), None, None, torch.tensor(sizes))
        v = cache.gather(tag, np.array(ids), p)
        assert len(v) == len(sizes)
        for r in v:
            expected = keys[:8] if tag == "en" else keys[8:]
            assert torch.equal(r[: len(expected), 0].int(), expected)


def stamps():
    n = HIDDEN + KNOWN
    roles = torch.zeros((2, n), dtype=torch.long)
    roles[:, :HIDDEN] = MASK
    task = Task(
        torch.rand((2, n, 384)),
        roles,
        torch.arange(n)[None].repeat(2, 1),
        torch.randint(0, 63, (2, n, 3)),
        torch.rand((2, n, 256)),
        roles >= 0,
        roles >= 0,
    )
    return task


def test_gradients_only_for_selected_conditions():
    torch.manual_seed(28500)
    batch = example()
    inp = stamps()
    raw = torch.randn(4, 35, 128)
    teacher = Painter(
        Configuration(channels=16, stride=4, restore=256, hidden=96, heads=2, depth=2, groups=48)
    )
    teacher.requires_grad_(False).eval()
    net, opt = learn.initialize("pretrain", "cpu")
    stat = learn.update(net, opt, 1, 64, practice=lambda j: inp, mentor=teacher)
    assert stat.isfinite().all() and stat[1] == 4 * HIDDEN
    assert not net.model.field.grouping.choice.weight.count_nonzero()
    assert all(p.grad is None for p in teacher.parameters())
    result = {}
    for arm in learn.ARMS:
        m, opt = learn.initialize(arm, "cpu", net.model.state_dict())
        out = learn.update(m, opt, 8, 64, read=(batch, raw), practice=lambda j: inp)
        assert len(out) == len(learn.READ) + len(learn.METRICS) + 1
        assert out.isfinite().all() and out[1] == 4
        assert bool(m.model.field.grouping.choice.weight.grad.abs().sum()) == (arm != "fixed")
        assert bool(m.predictor[0].weight.grad.abs().sum()) == (arm != "blocked")
        result[arm] = out
    assert len({float(z[0]) for z in result.values()}) == 1
    assert result["offset"][11] != result["aligned"][11] == result["blocked"][11]
