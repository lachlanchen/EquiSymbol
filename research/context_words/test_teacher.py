from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from . import teacher as t


def test_one_nonempty_interval_each():
    a = np.zeros((3, 70), dtype=t.align.PIECE)
    a["left"].fill(-1)
    a["right"].fill(-1)
    a["left"][0, :14] = [-1, 0, 0, 2, 2, 3, 4, 5, 7, 8, 9, 23, 24, 25]
    a["right"][0, :14] = [-1, 2, 2, 3, 4, 4, 4, 7, 8, 9, 22, 24, 25, 26]
    a["left"][1] = np.arange(70)
    a["right"][1] = np.arange(1, 71)
    a[2, :7] = a[1, :7]
    index, span = t.windows(a)
    assert index[0, :9].tolist() == [1, 3, 5, 7, 8, 9, 11, 12, 13]
    assert (span[0, 9:] == -1).all() and (span[2] == -1).all()
    assert index[1].tolist() == [int((i + 0.5) * 70 / 48) for i in range(48)]
    assert (span[1, :, 1] == span[1, :, 0] + 1).all()
    assert (span[0, 2] == [3, 4]).all()


def test_mean_ignores_padding_and_constant_offset():
    rnd = torch.Generator().manual_seed(400)
    values = torch.randn((6, 48, 1024), generator=rnd)
    proj = torch.from_numpy(t.frame())
    mask = torch.arange(48)[None, :] < torch.arange(0, 49, 9)[:, None]
    expected = t.reduce(values, mask, proj)
    shifted = values + torch.randn((6, 1, 1024), generator=rnd)
    shifted[~mask] = torch.nan
    torch.testing.assert_close(t.reduce(shifted, mask, proj), expected, atol=1e-6, rtol=2e-5)
    torch.testing.assert_close(expected.norm(dim=2), mask.float())
    # Column-wise sample of a hidden field can be used repeatedly without a text decoder.
    assert torch.equal(proj, torch.from_numpy(t.frame()))


def test_removing_unused_layers():
    class Example(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList(nn.Identity() for _ in range(24))

        def forward(self, input_ids, attention_mask, return_dict=True):
            y = (input_ids * attention_mask).float()[..., None].expand(-1, -1, t.HIDDEN)
            for layer in self.encoder.layer:
                y = layer(y)
            return SimpleNamespace(last_hidden_state=y)

    net = SimpleNamespace(roberta=Example())
    t.shallow(net, torch.tensor([[0, 2, 5, 2, 1]]))
    assert len(net.roberta.encoder.layer) == t.DEPTH
