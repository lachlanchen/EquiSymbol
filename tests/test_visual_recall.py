from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save
from radial.stream_visual_encoder import Block, Configuration, angles, GLYPH, MASK
from equisymbol.visual_recall import ContextReader, RecalledReader, GAINS, recalled, restore
from equisymbol.context_reader import PARAMETERS, EYE


@pytest.mark.parametrize("sign", [-1, 1])
def test_separate_gains_equal_matrix_scaling_and_derivatives(sign):
    """Compare against explicit row and column multiplication, including gradients."""
    from torch.func import functional_call

    torch.manual_seed(797)
    cfg = Configuration(channels=8, stride=2, heads=4, hidden=27, groups=8)
    net = Block(cfg).double().requires_grad_(False)
    state = torch.randn(2, 7, 16, dtype=torch.float64)
    theta = angles(cfg)[:, :, :7].double()
    gain = (sign * torch.rand(59, dtype=torch.float64)).requires_grad_()
    k, v, f = gain.split([16, 16, 27])
    packed = dict(net.named_parameters())
    packed["qkv.weight"] = torch.cat((torch.ones_like(k), k, v))[:, None] * packed["qkv.weight"]
    packed["contract.weight"] = packed["contract.weight"] * f
    target = functional_call(net, packed, (state, theta), strict=True)
    h = state
    for i in range(2):
        if i:
            target = functional_call(net, packed, (target, theta), strict=True)
        h = recalled(net, h, theta, gain)
        torch.testing.assert_close(h, target, rtol=2e-13, atol=1e-13)
    a = torch.autograd.grad(target.square().sum(), gain)[0]
    b = torch.autograd.grad(h.square().sum(), gain)[0]
    torch.testing.assert_close(b, a, rtol=1e-11, atol=1e-12)
    assert all(t.abs().min() > 0 for t in b.split([16, 16, 27]))


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(89)
    return ContextReader().eval().requires_grad_(False)


@pytest.mark.parametrize("route", ["canvas", "recall"])
def test_measurement_specialization_keeps_the_visual_state(base, route):
    net = RecalledReader.start(base, route)
    torch.manual_seed(719)
    x = torch.rand(3, 88, 384)
    roles = torch.full((3, 88), GLYPH)
    roles[:, 1::4] = MASK
    slots = torch.tensor([[1, 3, 13, 29], [5, 7, 21, 76], [1, 2, 45, 61]])
    fixed = base.encoder(x, roles)
    initial = net.measurement(x, roles, slots)
    torch.testing.assert_close(initial, base.measurement(x, roles, slots))
    assert net.size() == PARAMETERS + (GAINS if route == "recall" else 0)
    assert sum(net.inventory().values()) == net.size()
    net.adapt()
    assert {k for k, v in net.named_parameters() if v.requires_grad} == set(net.extras())
    before = net.restore(x, roles, slots)[0]
    actual = net.restore(x, roles, slots)[1]
    actual.sum().backward()
    for k, p in net.named_parameters():
        if k in net.extras():
            assert p.grad is not None and torch.isfinite(p.grad).all()
            if k == "gains":
                assert torch.all(p.grad.abs().sum(1) > 0)
        else:
            assert p.grad is None
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.01)
    opt.step()
    assert torch.equal(fixed, net.encoder(x, roles))
    assert not torch.equal(net.restore(x, roles, slots)[0], before)
    assert torch.equal(net.measurement(x, roles, slots), initial) == (route == "canvas")


def test_patch_cannot_store_or_overwrite_the_spelling_weights(tmp_path, base):
    holder = SimpleNamespace(
        arm="shared",
        fit="f" * 64,
        layer=base,
        eye=torch.nn.Linear(EYE, 1, bias=False).eval().requires_grad_(False),
    )
    patch = RecalledReader.start(base, "recall")
    extra = deepcopy(patch.extras())
    path = tmp_path / "new"

    def new(data):
        file = save(data)
        path.write_bytes(file)
        return restore(
            holder, path, route="recall", parent=holder.fit, checksum=sha256(file).hexdigest()
        )

    section = new(extra)
    assert section.eye is holder.eye
    assert torch.equal(section.layer.gains, patch.gains)
    with pytest.raises(ValueError, match="weight"):
        new({**extra, "names.foo": torch.ones(1)})
    with pytest.raises(ValueError, match="Invalid"):
        new({**extra, "gains": torch.full_like(patch.gains, float("nan"))})
    with pytest.raises(ValueError, match="Mismatched"):
        restore(holder, path, route="recall", parent="0" * 64, checksum="0" * 64)


def test_actual_optimizer_and_paired_curriculum(base):
    from research.drawing_again import train as tr
    import numpy as np

    assert (
        tr.digest(tr.ticks() + 1) == "b4d079a8118a4294b4ffcb91f525e16fd92a40233c9a14599e3f4af36b1b0337"
    )
    assert np.array_equal(tr.ticks() // 8, np.arange(4096))
    x = torch.rand(2, 168, 384)
    roles = torch.full((2, 168), GLYPH)
    roles[:, :144] = MASK
    x[:, :144] = 0
    fields = torch.arange(168)[None, :].expand(2, -1)
    labels = torch.zeros((2, 168, len(tr.base.task.RADIX)), dtype=torch.long)
    valid = torch.ones_like(roles, dtype=torch.bool)
    task = tr.base.images.Task(x, roles, fields, labels, torch.rand(2, 168, 256), valid, valid)
    teacher = tr.Artist(base)
    for route in ("canvas", "recall"):
        pupil = tr.Pupil(base, route)
        opt = tr.optimizer(pupil)
        stats = tr.base.task.update(pupil, opt, 1, 4096, practice=lambda _: task, mentor=teacher)
        assert torch.isfinite(stats).all()
        assert tr.invariant(pupil.model, base) == 15206071
        assert not torch.equal(pupil.model.canvas.paint[0].weight, base.canvas.paint[0].weight)
        if route == "recall":
            assert (pupil.model.gains != 1).any()


def test_comparisons_resample_windows_and_protect_different_masks():
    import numpy as np
    from research.drawing_again.evaluate import bootstrap, decide, NAMES, prior

    expected = np.full((15, 168), 0x5361)
    group = np.repeat(np.arange(3), 5)
    valid = np.ones((15, 168), bool)
    valid[:3, 1::2] = False
    data = {}
    for model, n in zip(NAMES, [4, 0, 4, 5], strict=True):
        z = expected.copy()
        z[np.arange(15) % 5 >= n] = 32
        addresses = dict.fromkeys(prior.ADDRESSES, None)
        addresses.update(dict(collection=group, valid=valid.copy(), target=expected, network=z))
        data[model] = addresses
    table = bootstrap(data, 4096)
    reps = table["all/hidden"]["paired"]
    assert reps["canvas-pretrain"]["gains"] == reps["canvas-pretrain"]["losses"] == 0
    assert reps["recall-canvas"]["gains"] == 3 * 144
    assert 0 < reps["canvas-shared"]["ci"][0] < 1
    assert reps["recall-shared"]["ci"] == [1.0, 1.0]
    ok = decide(table, {k: dict(retained=True) for k in ["canvas", "recall"]})
    assert ok["preferred"] == "canvas"
    data["canvas"]["valid"][0, 0] = False
    with pytest.raises(ValueError):
        bootstrap(data, 12)
