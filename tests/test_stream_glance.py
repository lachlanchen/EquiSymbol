import pytest
import torch

from radial.stream_glance import Field, Selector, pack, ungroup, ARMS, INTERVAL, GLYPH, PAD, RANK
from radial.stream_image_pointer import Page, marginal
from radial.stream_visual_quotation import blank_question


@pytest.mark.parametrize("stagger", [0, 2])
def test_group_round_trip_and_derivatives(stagger):
    for width in range(4, 101, 4):
        x = torch.randn(2, width, 4, requires_grad=True)
        live = torch.tensor([[True] * width, [True] + [False] * (width - 1)])
        y, m = pack(x, live, stagger)
        assert m[0].all() and m[1].sum() == 1
        flat = y.view(2, -1, 4)
        assert torch.equal(flat[:, stagger : stagger + width], x)
        if stagger:
            assert not flat[:, :2].any() and not flat[:, -2:].any()
            # A different group boundary every other round.
            assert torch.equal(y[0, 1], x[0, 2:6].flatten()) if width >= 8 else True
        out = ungroup(y, stagger, width)
        assert torch.equal(x, out)
        out.sum().backward()
        assert (x.grad == 1).all()


def example(t=29):
    n = torch.tensor([[4, 13], [3, 18]])
    keys = torch.randint(1, 12, (2, t))
    marks = torch.randint(0, 256, (2, t, 18), dtype=torch.uint8)
    return Page(keys, marks, None, n), torch.rand(12, 256)


def test_zero_input_cannot_recover_question_ink():
    torch.manual_seed(1)
    model = Selector("shift").eval()
    data, bank = example()
    blank = blank_question(data)
    y = model(blank, bank)
    bank[0].fill_(4)
    assert torch.equal(y, model(blank, bank))
    assert not torch.equal(y, model(data, bank))


@pytest.mark.parametrize("arm", ARMS)
def test_actual_legal_support_and_gradient(arm):
    torch.manual_seed(11)
    model = Selector(arm).eval()
    data, bank = example(23)
    h = model.states(data, bank)
    a, b, x, y = model.ends(h).split([1, 1, RANK, RANK], dim=-1)
    prediction = model(data, bank)
    check = torch.full_like(prediction, -torch.inf)
    for i, (q, n) in enumerate(data.sizes.tolist()):
        for j in range(q, q + n):
            for k in range(j, min(j + INTERVAL, q + n)):
                check[i, j * INTERVAL + (k - j)] = (
                    a[i, j, 0]
                    + b[i, k, 0]
                    + model.length[k - j]
                    + (x[i, j] * y[i, k]).sum() * RANK ** (-0.5)
                )
    torch.testing.assert_close(prediction, check, rtol=2e-5, atol=1e-6)
    loss = marginal(prediction, torch.tensor([[4 * 96 + 5], [5 * 96 + 5]])).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(layer.qkv.weight.grad.abs().sum() > 0 for layer in model.field.blocks)


def test_padding_and_hidden_cells():
    torch.manual_seed(7)
    model = Field("shift").eval()
    x = torch.rand(1, 24, 256)
    for t in range(1, 20):
        roles = torch.full((1, 24), PAD)
        roles[:, :t] = GLYPH
        result = model(x, roles)
        changed = x.clone()
        changed[:, t:] = torch.rand_like(changed[:, t:]) * 13
        torch.testing.assert_close(result, model(changed, roles), rtol=0, atol=0)
        c = (t + 3) // 4 * 4
        torch.testing.assert_close(result[:, :c], model(x[:, :c], roles[:, :c]), rtol=1e-4, atol=1e-5)
        assert not result[:, t:].any()


def test_shared_interventions_and_accounting():
    torch.manual_seed(9)
    model = Selector("shift").eval()
    assert model.dimensions()["total"] == 381666
    assert Selector("wide").dimensions()["total"] == 1461538
    other = Selector("fixed").eval()
    other.load_state_dict(model.state_dict())
    assert other.dimensions()["total"] == model.dimensions()["total"]
    data, bank = example(960)
    assert not torch.equal(model(data, bank), other(data, bank))
    data = data._replace(sizes=torch.tensor([[1, 959], [958, 2]]))
    y = model(data, bank).view(2, 960, 96)
    assert torch.isfinite(y[0, 1:865]).all()
    assert torch.isfinite(y[1]).sum() == 3
    hits = []
    hook = model.field.blocks[0].register_forward_hook(lambda *args: hits.append(1))
    model(data, bank)
    hook.remove()
    assert len(hits) == 3
    with pytest.raises(ValueError):
        Selector("wide", field=model.field)
    with pytest.raises(ValueError):
        model(data, torch.rand(12, 384))
