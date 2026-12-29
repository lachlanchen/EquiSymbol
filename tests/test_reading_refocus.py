import numpy as np
import torch
from torch import nn
from research.ink_span import optics
from research.reading_refocus import focus, lines, prepare


def test_nonoverlap_and_aliases():
    ids = prepare.singles([1, 2, 2, 5, 6], 6)
    assert list(ids) == [-1, 0, -1, -1, -1, 3, 4]
    rows = np.ones((1, 2, 56), np.uint16)
    rows[0, 0, 23] = 2
    rows[0, 0, 24:48] = 5
    rows[0, 1, 5] = 0
    read, n = prepare.chunks(rows, ids)
    assert n == 3 and read.shape == (2, 24)
    np.testing.assert_equal(read[:, 0], [3, 0])


def test_glyph_advance_keeps_every_nonzero():
    img = np.zeros((32, 32), np.uint8)
    img[3, 1] = 123
    img[19, 24] = 253
    made, n = prepare.crop(img, 15)
    assert n == 24 and made[3, 0] == 123 and made[19, 23] == 253 and made.sum() == 376


def test_band_geometry():
    torch.manual_seed(339)
    widths = torch.randint(6, 33, (64, 24))
    widths[0, :] = 32
    widths[1, :] = 6
    offset = torch.full((64, 1), 31)
    gap = torch.randint(0, 7, widths.shape)
    gap[0] = 6
    info, (_, _, _) = lines.address(widths, offset, gap)
    assert info["last"][0] == 943 and info["site"].max() < 240
    assert torch.all(info["occupied"].sum(-1) == 24)
    assert torch.equal(
        info["site"] * 4 + info["shift"],
        offset + gap.cumsum(1) + widths.cumsum(1) - widths + widths // 2,
    )


def test_loss_projection_gradient():
    torch.manual_seed(5714)
    x = torch.randn(6, 4, 18, requires_grad=True, dtype=torch.double)
    directions = torch.randn(18, 10, dtype=x.dtype)
    target = torch.randn(6, 4, 10, dtype=x.dtype)
    p = x.softmax(-1)
    raw = focus.error(p, target, directions).mean()
    gp, gx = torch.autograd.grad(raw, (p, x))
    a, b = focus.pullback(p.detach(), target, directions)
    torch.testing.assert_close(a, gp, rtol=1.0e-13, atol=1.0e-15)
    torch.testing.assert_close(b, gx, rtol=1.0e-13, atol=1.0e-15)
    torch.testing.assert_close(gx.sum(-1), torch.zeros(6, 4, dtype=x.dtype))


def test_direction_equivalence_and_risk():
    # Three possible visible forms, one redundant language dimension.
    d = torch.tensor([[0.0], [2.0], [1.0]], dtype=torch.double)
    p = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=d.dtype)
    assert torch.equal(focus.error(p, p.flip(0) @ d, d), torch.zeros(2))
    q = torch.tensor([[1.0, 0.0, 0.0], [0.1, 0.8, 0.1]], dtype=d.dtype)
    score = focus.error(p[0], q @ d, d).mean()
    mean = q.mean(0) @ d
    pieces = focus.error(p[0], mean, d) + focus.error(q, mean, d).mean()
    torch.testing.assert_close(score, pieces)


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Conv1d(32, 133, 4, 4)
        self.basis = nn.Parameter(torch.randn(21, 96))

    def forward(self, x):
        z = self.trunk(x.float() / 255).transpose(1, 2)
        return z[..., :37], z[..., 37:]

    def score(self, queries):
        return queries @ self.basis.T


def build():
    widths = torch.randint(7, 33, (6, 21))
    widths[0] = 32
    ink = torch.randint(0, 256, (6, 21, 32, 32), dtype=torch.uint8)
    ink *= torch.arange(32)[None, None, None, :] < widths[:, :, None, None]
    return lines.Library(
        optics.Bank(ink, widths, torch.arange(4), torch.arange(10)),
        torch.randint(0, 21, (20, 24)),
    )


def test_identical_views_and_supervised_baseline():
    torch.manual_seed(78)
    pool = build()
    b = lines.sample(pool, n=32)
    assert b["clean"].sum() > 0
    assert b["erased"].sum() > 0
    for i in range(32):
        assert torch.equal(
            b["original"][i].reshape(32, 24, 32).transpose(0, 1),
            pool.bank.tiles[0, b["label"][i]],
        )
        if b["clean"][i]:
            assert not b["erased"][i].any()
            for j in range(24):
                w = b["width"][i, j]
                x = b["site"][i, j] * 4 + b["shift"][i, j] - w // 2
                original = pool.bank.tiles[b["face"][i, 0], b["label"][i, j], :, :w]
                assert torch.equal(original, b["gray"][i, :, x : x + w])
    a = Small()
    t = Small()
    d = torch.randn(21, 9)
    loss, metrics = focus.objective(a, t, d, b, "labels", False)
    reference, _ = optics.cost(a, dict(b, valid=torch.ones(32, dtype=torch.bool)))
    assert torch.equal(loss, reference)
    values = []
    for name in ("partner", "focus"):
        objective, items = focus.objective(a, t, d, b, name, False)
        assert torch.equal(metrics[1], items[1]) and objective > loss
        values.append(items[2].item())
        objective.backward()
        assert t.trunk.weight.grad is None and torch.isfinite(a.trunk.weight.grad).all()
    assert values[0] != values[1]
