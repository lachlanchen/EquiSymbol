"""Check the dense operator, seam, latent and actual visual input/output paths."""

from dataclasses import replace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from equisymbol.pooled_reader import PooledReader, Grouping, Reader, pool, spread, Page, HOME, MASK, PAD
from radial.stream_folio import Folio, Glyph
from radial.stream_scalar import modes
from research.stream_legend import sha


def sample():
    torch.manual_seed(112843)
    net = PooledReader()
    torch.nn.init.normal_(net.field.grouping.choice.weight, std=0.25)
    return net


def data(t=41):
    page = Page(
        torch.randint(1, 63, (3, t)),
        torch.randint(0, 255, (3, t, 18), dtype=torch.uint8),
        None,
        torch.tensor([[t // 3, t - t // 3], [2, t - 4], [1, 1]]),
    )
    return page, torch.rand(63, 256)


def full(plan, i):
    shift = 0 if plan.shift is None else int(plan.shift[i, 0])
    w = plan.weights[i]
    matrix = torch.zeros(plan.size, len(w))
    for j in range(plan.size):
        a, b = divmod(j + shift, 4)
        for k, v in enumerate(w[a, b]):
            if v != 0:
                assert 0 <= a - 1 + k < len(w)
                matrix[j, a - 1 + k] = v
    return matrix


@pytest.mark.parametrize("fixed", [False, True])
def test_adjoint_and_local_seam(fixed):
    torch.manual_seed(417)
    grouping = Grouping()
    torch.nn.init.normal_(grouping.choice.weight, std=1.0)
    for t in (2, 5, 6, 7, 8, 9, 19, 40, 49):
        n = torch.tensor([t, t, 2, t - 1 if t >= 3 else 2])
        q = torch.tensor([1, t - 1, 1, max(1, (t - 1) // 2)])
        x = torch.randn(4, t, 96, requires_grad=True)
        live = torch.arange(t)[None] < n[:, None]
        plan = grouping(x, live, q, fixed)
        y = torch.randn(4, plan.mass.size(1), 96, requires_grad=True)
        p, u = pool(x, plan), spread(y, plan)
        gx, gy = torch.autograd.grad((p.square().mean() + u.square().mean()), (x, y))
        assert gx.isfinite().all() and gy.isfinite().all()
        for i in range(len(n)):
            W = full(plan, i).detach()
            d = W.sum(0)
            torch.testing.assert_close(W.sum(1), live[i].float())
            torch.testing.assert_close(plan.mass[i, :, 0], d)
            assert not (W[: q[i], ~plan.question[i]] > 0).any()
            assert not (W[q[i] :, plan.question[i]] > 0).any()
            torch.testing.assert_close(p[i], (W.T @ x[i]) / d.clamp_min(HOME)[:, None])
            torch.testing.assert_close(u[i], W @ y[i])
            torch.testing.assert_close(
                (u[i] * x[i]).sum(), (p[i] * y[i] * d[:, None]).sum(), atol=5e-5, rtol=5e-5
            )
            c = spread(plan.live.float().unsqueeze(-1), plan)[i, :, 0]
            torch.testing.assert_close(c, live[i].float())


def test_hidden_padding_and_movement():
    net = sample().eval()
    page, bank = data()
    scores, _, assignment = net.fields(page, bank)
    altered = page.source.clone()
    altered[0, :13] = 1
    altered[1, -2:] = 2
    another = page._replace(source=altered, layout=page.layout.flip(1))
    _, _, changed = net.fields(another, bank)
    passage = ~assignment.question[0]
    assert torch.equal(assignment.weights[0, passage], changed.weights[0, passage])
    assert (assignment.weights[0, ~passage] != changed.weights[0, ~passage]).any()
    scores2 = net(page._replace(source=altered), bank)
    torch.testing.assert_close(scores[1:], scores2[1:])
    for i, n in enumerate(page.sizes[:, 1].tolist()):
        assert scores[i].isfinite().sum() == n * (n + 1) // 2
    assert net.size() == 382551 and net.size() + 18870 <= 405661
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == net.size()
    # No pad-dependent global features at test time.
    cut = Page(page.source[:1], page.layout[:1], None, page.sizes[:1])
    padded = Page(
        torch.nn.functional.pad(cut.source, (0, 19)),
        torch.nn.functional.pad(cut.layout, (0, 0, 0, 19)),
        None,
        cut.sizes,
    )
    torch.testing.assert_close(net(cut, bank), net(padded, bank)[:, : 41 * 96], rtol=1e-4, atol=1e-5)


def test_gradient_separates_pooling_and_ink():
    net = sample().train()
    page, bank = data(140)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = net(page, bank)
        ce = -scores.log_softmax(1)[:, 46 * 96].mean()
    ce.backward()
    assert net.pen.weight.grad is None
    assert net.field.grouping.choice.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    net.zero_grad(set_to_none=True)
    x = torch.rand(2, 24, 256)
    roles = torch.zeros(2, 24, dtype=torch.long)
    roles[:, 3:8] = MASK
    roles[:, 20:] = PAD
    net.eval()
    sites = torch.arange(3, 8)[None].repeat(2, 1)
    ink, letters = net.restore(x, roles, sites)
    assert torch.equal(letters, net.name(ink))
    assert torch.equal(ink * 255, (ink * 255).round())
    x2 = x.clone()
    x2[roles > 0] = 1
    assert torch.equal(ink, net.restore(x2, roles, sites)[0])
    net.train()
    ink, letters = net.restore(x, roles, sites)
    (letters.square().mean() + ink.mean()).backward()
    for param in [net.field.eye[0].weight, net.pen.weight, net.interpret.weight]:
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0


def test_reopen_ink_and_read_unnamed_photograph(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file(sample().state_dict(), str(path))
    with pytest.raises(ValueError):
        Reader.load(path, arm="aligned", checksum="x")
    with pytest.raises(ValueError):
        Reader.load(path, arm="fixed", checksum=sha(path))
    model = Reader.load(path, arm="aligned", checksum=sha(path), compiled=False)
    rng = np.random.default_rng(8)
    q, p = (Folio(tuple(Glyph(13, 17, rng.bytes(13 * 17 * 4)) for j in range(n))) for n in (5, 37))
    result = model.select(q, p)
    assert result.pictures == p.take(range(result.start, result.stop))
    renamed = Folio(tuple(replace(g, text="Z", suggested="木") for g in p.cells))
    assert model.select(q, renamed) == result
    draw = model.complete(p, [6, 4, 5])
    assert len(draw.original) == len(draw.text) == 3
    assert draw == model.complete(renamed, [6, 4, 5])
    assert draw == model.complete(
        Folio(tuple(p.cells[0] if i in (4, 5, 6) else g for i, g in enumerate(p.cells))), [6, 4, 5]
    )
    actual = (
        torch.from_numpy(np.stack([255 - g.pixels()[..., 0] for g in draw.original.cells]))
        .float()
        .flatten(1)
        / 255
    )
    values, logs = modes(model.layer.name(actual))
    assert values.tolist() == [list(d) for d in draw.digits]
    torch.testing.assert_close(logs, torch.tensor(draw.logp), atol=2e-5, rtol=2e-5)
    for invalid in ([], [-1], [len(p)], [True], [4, 4]):
        with pytest.raises(ValueError):
            model.complete(p, invalid)
    assert len(model.complete(q, tuple(range(5))).original) == 5
