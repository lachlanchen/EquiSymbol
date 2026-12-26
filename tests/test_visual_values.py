from types import SimpleNamespace
import pytest
import torch
from torch import nn

from equisymbol.visual_dialogue import visual_values as v


def layout():
    return v.Layout.from_rows(
        [[v.IMAGE_ID] * 2 + [2] + [v.IMAGE_ID] * 3, [5, v.IMAGE_ID, 6]],
        7,
        "cpu",
        expected=[5, 1],
    )


@pytest.mark.parametrize("arm", v.ARMS)
def test_sparse_exact_support_and_gradients(arm):
    torch.manual_seed(2)
    field = v.Values(arm, rank=2, width=7, out=4)
    x = torch.randn(2, 7, 7, requires_grad=True)
    y = torch.randn(2, 7, 4, requires_grad=True)
    loc = layout()
    assert loc.lengths == (2, 3, 1)
    assert loc.index.tolist() == [0, 1, 3, 4, 5, 8]
    assert torch.equal(field(x, y, loc), y)
    with torch.no_grad():
        field.B.normal_()
    out = field(x, y, loc)
    dense = torch.zeros_like(y)
    for row, seq in [(0, [0, 1]), (0, [3, 4, 5]), (1, [1])]:
        diff = x[row, seq] @ field.A.T @ field.B.T
        if arm == "detail":
            diff = diff - diff.mean(0)
        dense[row, seq] = diff
    torch.testing.assert_close(out, y + dense)
    cotangent = torch.randn_like(y)
    params = (x, y, field.A, field.B)
    assert torch.equal(out[1, 2:], y[1, 2:])
    for actual, expect in zip(
        torch.autograd.grad(out, params, cotangent),
        torch.autograd.grad(y + dense, params, cotangent),
        strict=True,
    ):
        torch.testing.assert_close(actual, expect, atol=1e-6, rtol=1e-5)


def test_two_question_least_energy():
    w = torch.tensor([0.0, 0.1, 0.07, 0.12, 0.09], dtype=torch.double)
    other = torch.tensor([0.09, 0.08, 0.02, 0.17, 0.04], dtype=torch.double)
    a = w - other
    p = a - a.mean()
    closest = 1.8 * p / p.square().sum()
    assert abs(float(closest.sum())) < 1e-12
    assert float((w @ closest) - (other @ closest)) == pytest.approx(1.8)
    torch.manual_seed(2)
    for trial in torch.randn(27, 5, dtype=torch.double):
        v = trial - trial.mean()
        v = v * 1.8 / (a @ v)
        assert v.norm() > closest.norm()
        assert (
            float((w @ v - other @ v) ** 2)
            <= float(p.square().sum() * v.square().sum()) + 1e-12
        )


def test_centring_never_uses_following_answer_or_other_picture():
    torch.manual_seed(5)
    f = v.Values("detail", width=7, out=3, rank=6)
    with torch.no_grad():
        f.B.normal_()
    x = torch.randn(2, 7, 7)
    y = torch.randn(2, 7, 3)
    out = f(x, y, layout())
    assert torch.equal(out[1], y[1])
    z = x.clone()
    z[:, 3:] = 500
    assert torch.equal(out[0, :2], f(z, y, layout())[0, :2])
    first = out[0, :2] - y[0, :2]
    torch.testing.assert_close(first.sum(0), torch.zeros(3), rtol=0, atol=1e-6)


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        slot = SimpleNamespace(self_attn=SimpleNamespace(v_proj=self.linear))
        self.language_model = SimpleNamespace(layers=[slot])

    def forward(self, input_ids, x, pixel_values=None, image_grid_thw=None, fail=False):
        if fail:
            raise RuntimeError("broken")
        return self.linear(x)


@pytest.mark.parametrize("arm", v.ARMS)
def test_no_update_during_decoding_or_text_only(arm):
    torch.manual_seed(1)
    net = Trunk().eval()
    f = v.Memory(arm, blocks=1, width=3, rank=4, out=2).requires_grad_(False)
    f.transforms[0].B.normal_()
    source = dict(
        input_ids=torch.tensor([[v.IMAGE_ID, v.IMAGE_ID, 50]]),
        x=torch.randn(1, 3, 3),
        pixel_values=torch.ones(1),
        image_grid_thw=torch.tensor([[1, 2, 4]]),
    )
    plain = dict(input_ids=torch.tensor([[51]]), x=torch.randn(1, 1, 3))
    base = net(**source)
    text = net(**plain)
    seen = []
    with f.apply_to(net, trace=seen):
        now = net(**source)
        assert not torch.equal(base, now)
        assert torch.equal(now[:, -1], base[:, -1])
        assert not net.linear._forward_hooks and not f.busy
        for _ in range(7):
            assert torch.equal(text, net(**plain))
        assert seen == [dict(rows=1, width=3, lengths=[2])]
        with pytest.raises(RuntimeError, match="broken"):
            net(**source, fail=True)
        assert not net.linear._forward_hooks and not f.busy
        assert torch.equal(now, net(**source))
        with pytest.raises(ValueError, match="encoder"):
            net(**(source | dict(image_grid_thw=torch.tensor([[1, 4, 4]]))))
    assert not net._forward_pre_hooks and not net._forward_hooks
    assert torch.equal(net(**source), base)


def test_invalid_layout():
    with pytest.raises(ValueError, match="truncation"):
        v.Layout.from_rows([[1, 2]], 1, "cpu")
    with pytest.raises(ValueError, match="encoder"):
        v.Layout.from_rows([[v.IMAGE_ID, 2]], 2, "cpu", expected=[2])
