from hashlib import sha256

import pytest
import torch
import torch.nn.functional as F

from radial.ilm import line_net
from research.line_eye import train, objective as obj


def sample():
    p = torch.arange(32 * 136, dtype=torch.int32).reshape(1, 32, 136).to(torch.uint8)
    v = torch.tensor([[1, 2, 88, 28534, 0], [2, 3, 4, 5, 6]], dtype=torch.int32)
    m = torch.tensor(
        [
            [[13, 5], [25, 13], [41, 14], [61, 19], [0, 0]],
            [[12, 3], [21, 10], [40, 23], [76, 35], [101, 10]],
        ],
        dtype=torch.float32,
    )
    return torch.cat([p, p.flip(-1)]), v, m


def test_mask_and_swap():
    x, y, m = sample()
    hide = (y == 2) | (y == 88)
    o = obj.cover(x, m[..., 0], m[..., 1], hide)
    assert o[0, :, 18:32].count_nonzero() == 0 and o[0, :, 34:48].count_nonzero() == 0
    assert o[1, :, 10:14].count_nonzero() == 0 and torch.equal(x[1, :, 14:], o[1, :, 14:])
    assert torch.equal(x[0, :, :18], o[0, :, :18])
    marks = torch.tensor([0, 1, 2, 3, 4, 0, 5])
    paired = obj.remap(marks)
    assert torch.equal(paired.sort().values, marks.sort().values)
    assert (paired[marks > 0] != marks[marks > 0]).all()
    assert (paired[marks == 0] == 0).all()


def test_body_initializer_and_code():
    refs = set()
    for arm in line_net.METHODS:
        torch.manual_seed(128)
        learner = obj.Student(arm)
        refs.add(sha256(train.state(learner.reader.body)).hexdigest())
        assert line_net.encoder_parameters(learner.reader)["output"] == 97 * (
            28534 if arm == "flat" else 104
        )
    assert len(refs) == 1
    assert obj.targets("cpu").shape == (28534, 8)
    assert train.rate(0, 600) < train.rate(24, 600) and train.rate(599, 600) == pytest.approx(3e-5)


@pytest.mark.parametrize("arm", line_net.METHODS)
def test_train_to_serve(arm, tmp_path):
    torch.manual_seed(44)
    model = obj.Student(arm).to(memory_format=torch.channels_last)
    rare = F.normalize(torch.randn(28534, 64))

    def gen():
        return torch.Generator().manual_seed(101)

    x, y, m = sample()
    batch = obj.prepare(x, y, m, gen())
    opt = torch.optim.AdamW(model.parameters())
    err, summary = model(x, y, m, gen(), obj.targets("cpu"), rare)
    assert err.isfinite()
    summary = obj.summarize(summary, 1)
    assert summary["positions"] + summary["hidden"] == 9
    assert int(batch[-1].sum()) == summary["hidden"]
    err.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.reader.body[0][0].weight.grad.abs().max() > 0
    assert model.reader.select[2].weight.grad.abs().max() > 0
    if model.projector is not None:
        assert model.projector[2].weight.grad.abs().max() > 0
    opt.step()
    bits = train.state(model.reader)
    path = tmp_path / (arm + ".safetensors")
    path.write_bytes(bits)
    test = line_net.load(path, sha256(bits).hexdigest())
    assert not test.training
    assert not any(p.requires_grad for p in test.parameters())
    model.reader.eval()
    a, z = model.reader(x.float() / 255)
    b, w = test(x.float() / 255)
    assert a.shape == (2, 68, 4)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(test.classify(w[:, 3]), model.reader.classify(z[:, 3]))
    with pytest.raises(ValueError):
        line_net.load(path, "0" * 64)
    with pytest.raises(ValueError):
        test(torch.rand(1, 31, 136))
