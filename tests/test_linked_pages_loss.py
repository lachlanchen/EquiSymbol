import torch
import pytest
from research.linked_pages import loss as f


def test_additive_contrast_is_zero_and_no_missing_arm():
    x = torch.arange(12, dtype=torch.float32)
    a, b, c, d = x.chunk(4)
    z = torch.stack([a + c, a + d, b + c, b + d])
    assert f.contrast(z).abs().max() == 0
    with pytest.raises(ValueError):
        f.contrast(z[:3])


def test_difference_isolated_labels_and_wrong_direction():
    y = torch.eye(3)[[0, 1, 1, 0]].requires_grad_()
    assert f.interaction(y, y)[0] == 0
    assert f.interaction(y[[1, 0, 3, 2]], y)[0] > 3
    assert f.interaction(y[:1].expand(4, -1), y)[0] > 0.9


def test_gradients_and_end_of_prompt():
    gen = torch.Generator().manual_seed(4)
    h = torch.randn(4, 6, 8, generator=gen, requires_grad=True)
    t = torch.randn(4, 8, generator=gen, requires_grad=True)
    starts = [1, 3, 4, 2]
    s = f.prompt_vectors(h, starts)
    actual = f.interaction(s, t)[0]
    a = torch.nn.functional.normalize(s, dim=1)
    b = torch.nn.functional.normalize(t.detach(), dim=1)
    e = b[0] - b[1]
    contrast = (a[0] - a[1] - a[2] + a[3]) / 2
    direct = ((contrast - e) ** 2).sum() / (0.04 + (e**2).sum())
    torch.testing.assert_close(actual, direct)
    expected = torch.autograd.grad(direct, h, retain_graph=True)[0]
    actual.backward()
    assert t.grad is None
    torch.testing.assert_close(h.grad, expected)
    for i, j in enumerate(starts):
        assert h.grad[i, j:].abs().max() == 0
        assert h.grad[i, j - 1].abs().max() > 0
