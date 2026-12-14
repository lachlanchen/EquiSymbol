import torch
import pytest
from radial.stream_joined_ink import Fusion, OBSERVED
from radial.stream_reading_layer import Layer
from research.stream_joined_ink_loss import batch_loss, objective


def sample():
    torch.manual_seed(7319)
    parent = Layer(522, "field").eval()
    net = Fusion(522).attach(parent.state_dict()).eval()
    x = torch.randn(2, 4, OBSERVED) * 0.05
    keys = torch.randn(522, 288) * 0.05
    keep = torch.arange(4)[None, :] < torch.tensor([[4], [3]])
    return net, parent, x, keys, keep


def test_continuity_and_suppression():
    net, base, x, k, m = sample()
    y = base(x[..., :384], k[:, :128], m)
    torch.testing.assert_close(net(x, k, m), y)
    with torch.no_grad():
        net.scale.bias[1] = 0.7
        net.stroke.weight.normal_()
    assert not torch.equal(net(x, k, m).argmax(-1), y.argmax(-1))
    torch.testing.assert_close(net(x, k, m, suppress=True), y)
    other = x.clone()
    other[:, :, -163:] *= -3
    torch.testing.assert_close(net(other, k, m, suppress=True), y)
    with pytest.raises(ValueError):
        net(x[:, :, :384], k, m)
    with pytest.raises(ValueError):
        net(x, k[:, :128], m)


def test_both_gradients_and_blanks():
    net, _, x, k, m = sample()
    z, c = net.vectors(net.contextual(x, m), x)
    assert torch.equal(c, torch.tensor([1.0, 0.0]).expand_as(c))
    gold = torch.arange(8)
    gold[-1] = -100
    loss, v = objective(net, z.flatten(0, 1), k, gold)
    loss.backward()
    assert v[2] == 7 and (net.scale.weight.grad.norm(dim=1) > 0).all()
    assert net.stroke.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        objective(net, z.flatten(0, 1), k.clone().requires_grad_(), gold)
    loss, w, _ = batch_loss(net, (x, m, x[:, :1], torch.cat((gold, gold[:2])), None), k)
    assert loss > 0 and torch.equal(w[2:], torch.tensor([9, 9, 0, 0, 0, 0, 9]))


def test_signed_coefficients_act_before_normalization():
    net, _, x, k, m = sample()
    with torch.no_grad():
        net.scale.bias.copy_(torch.tensor([-0.5, -0.25]))
    h = net.contextual(x, m)
    _, c = net.vectors(h, x)
    assert (c[..., 0] < 1).all() and (c[..., 1] < 0).all()
    w, b = net.head.expand()
    manual = (
        h @ w.T
        + b
        + 48 * c[..., :1] * (x[..., :128] @ k[:, :128].T)
        + 32 * c[..., 1:] * (x[..., 384:544] @ k[:, 128:].T)
    )
    torch.testing.assert_close(net(x, k, m), manual, atol=1e-5, rtol=1e-5)


def test_coupon_accounting_and_recount():
    from research import grade_stream_joined_ink as g, check_stream_joined_ink as check
    import itertools

    assert len(g.EYES) == 9 and len(g.NEW) == 4
    values = []
    for lang, n in (("en", 96), ("zh", 76)):
        for serial, slot in itertools.product(range(n), range(2)):
            block = {}
            for name in g.EYES:
                hit = serial < (n - 2 if name in g.ACTIVE else n // 2)
                block[name] = dict(
                    question=g.previous.cells("ad", "ab", {"a"}),
                    passage=g.previous.cells("bc", "ac", {"c"}),
                    answers={
                        arm: dict(exact=hit, uses_mark=True, mistaken_mark=False) for arm in g.arms(name)
                    },
                )
            values.append(
                dict(doc=serial, lang=lang, slot=slot, editions={k: block for k in g.trial.VIEWS})
            )
    scores = g.metrics(values)
    assert g.decide(scores)["option"] == "fusion-field"
    rows = values[:192]
    for family in g.NEW:
        assert check.verify_block(rows, "matched", scores["en"]["matched"], family) > 0
