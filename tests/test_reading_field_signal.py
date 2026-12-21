import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue import reading_field as f
from research.reading_field import observations, train


def test_scale_mass_and_corners():
    for shape in [(3, 7), (1280, 768), (720, 15501), (97, 1)]:
        for budget in [f.OVERVIEW, f.WHOLE, f.ZOOM]:
            n, m = f.grid(shape, budget)
            assert 0.8 * budget <= n * m <= budget
            p = np.zeros((n, m))
            p[-1, -1] = 1
            box, mass = f.window(p, shape)
            assert mass == 1 and box[-2:] == shape
            assert f.window(np.ones_like(p) / p.size, shape)[0][:2] == (0, 0)
    with pytest.raises(ValueError):
        f.window(np.array([[0.3, 0.6]]), (10, 20))


def test_each_word_counts_once():
    dense = observations.target((1, 3), [[0, 0, 1, 2], [1, 0, 3, 2]], (3, 2))
    np.testing.assert_array_equal(dense, [[0.5, 0.25, 0.25]])
    over = observations.target((3, 2), [[0, 0, 100, 22]], (100, 22))
    np.testing.assert_allclose(over, np.ones((3, 2)) / 6)
    with pytest.raises(ValueError):
        observations.target((1, 3), [[0, 0, 4, 2]], (3, 2))


def test_rectangle_and_interleaved_heads():
    gen = torch.Generator().manual_seed(333)
    q, k = [torch.randn((1, 15, h, 8), generator=gen) for h in (6, 2)]
    phase = torch.randn((1, 15, 8), generator=gen)
    scale = 8 ** (-0.5)
    got = f.sample_logits(q, k, phase.cos(), phase.sin(), 2, 7, scale)

    def rotate(v):
        a, b = v.chunk(2, -1)
        return v * phase.cos().unsqueeze(-2) + torch.cat(
            (-b, a), -1
        ) * phase.sin().unsqueeze(-2)

    first = rotate(q)[0].transpose(0, 1)
    last = rotate(k)[0].transpose(0, 1).repeat_interleave(3, dim=0)
    expected = (first @ last.transpose(-1, -2)) * scale
    torch.testing.assert_close(got, expected[:, [9, -1], 2:9].permute(1, 2, 0))


def test_no_off_grid_air_and_matching_derivatives():
    torch.manual_seed(42)
    for h, w in [(1, 1), (1, 7), (2, 3), (5, 4)]:
        n = h * w
        signal = torch.randn(2, n + 13, 2, requires_grad=True)
        area = signal[:, :n].reshape(2, h, w, 2)
        truth = f.surround(area)
        cost = torch.randn_like(truth)
        valid = torch.arange(n + 13)[None, :].expand(2, -1) < n
        edges = torch.from_numpy(train.topology((h, w), n + 13))[None].expand(2, -1, -1)
        study = train.padded(signal, valid, edges)
        assert study[:, n:].isneginf().all()
        trimmed = study[:, :n].reshape(2, h, w)
        torch.testing.assert_close(trimmed, truth)
        gs = [
            torch.autograd.grad((cost * z).sum(), signal)[0] for z in (trimmed, truth)
        ]
        torch.testing.assert_close(*gs)
        if h == 2 and w == 3:
            torch.testing.assert_close(
                truth[0, 0, 0], area[0, 0, 0, :].sum() - area[0, :2, :2, 1].mean()
            )


def test_maximal_invariant():
    gen = torch.Generator().manual_seed(1102)
    x = torch.randn(2, 35, 6, generator=gen)
    theta = torch.randn(2, 6, generator=gen) * 0.2
    y = (
        x
        + torch.randn(1, 35, 6, generator=gen) * 3
        + torch.randn(2, 1, 6, generator=gen) * 0.5
    )

    def field(data, arm):
        return f.field(data, (7, 5), theta, arm)

    np.testing.assert_allclose(field(x, "field"), field(y, "field"), rtol=3.0e-6)
    assert abs(field(x, "after") - field(y, "after")).sum() > 0.1
    z = torch.zeros(1, 6)
    assert f.locate(x, (5, 7), (200, 400), z, "difference")[0] == (0, 0, 58, 160)


def test_visual_carrier_for_unencoded_shape():
    from PIL import Image

    g = Image.new("RGB", (7, 5), "white")
    g.putpixel((0, 0), (7, 9, 11))
    carrier = f.preserve(g)
    assert len(carrier.unidentified) == 1
    assert carrier.ink.cells[0].original().convert("RGB").tobytes() == g.tobytes()
