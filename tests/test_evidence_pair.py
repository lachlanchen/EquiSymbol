from hashlib import sha256
import numpy as np
import pytest
import torch
from safetensors.torch import save
from equisymbol import evidence_pair as m


def test_pair_and_padding():
    torch.manual_seed(17)
    net = m.PairIndex().eval()
    assert sum(t.numel() for t in net.parameters()) == 13025
    x = torch.rand((2, 5, 6, 96))
    z = net(x)
    assert torch.equal(z, z.transpose(1, 2))
    y = m.masked(z, torch.tensor([5, 2]))
    assert (torch.isfinite(y).sum(1) == torch.tensor([10, 1])).all()
    assert y[1].argmax() == 1
    a = np.array([4, 1, 2, 3, 0])
    xx = x[:, a][:, :, np.r_[0, a + 1]]
    assert torch.allclose(z[:, a][:, :, a], net(xx), rtol=1e-5, atol=1e-6)
    assert torch.allclose(z[1, :2, :2], net(x[1:2, :2, :3])[0], atol=1e-6)


def test_control_sees_no_pair_features():
    torch.manual_seed(41)
    net = m.PairIndex()
    x = torch.rand((3, 8, 9, 96), requires_grad=True)
    loss = net(x, individual=True)[:, 0, 2].sum()
    loss.backward()
    assert x.grad[:, :, 0].abs().max() > 0 and x.grad[:, :, 1:].count_nonzero() == 0
    x.grad.zero_()
    net(x)[:, 0, 2].sum().backward()
    assert x.grad[:, 2, 1].abs().max() > 0 and x.grad[:, 0, 3].abs().max() > 0


def test_replay_and_ties(tmp_path):
    f = tmp_path / "weights"
    f.write_bytes(save(m.PairIndex().eval().state_dict()))
    digest = sha256(f.read_bytes()).hexdigest()
    s = m.Selector.load(f, checksum=digest)
    with pytest.raises(ValueError):
        m.Selector.load(f, checksum="bad")
    x = np.zeros((5, 6, 96))
    answer = s.choose(x)
    assert answer.indices == (0, 1) and answer.probability == pytest.approx(0.1)
    assert len(answer.margins) == 10 and not any(z for _, _, z in answer.margins)
    assert m.Selector().choose(x).probability is None
    with pytest.raises(ValueError):
        s.choose(x * np.nan)
    x[2, 0, 2] = 0.5
    x[4, 0, 2] = 0.8
    assert m.Selector().choose(x).indices == (2, 4)
