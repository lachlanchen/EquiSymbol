import numpy as np
import torch
import pytest

from equisymbol.pooled_reader import PooledReader
from research.pooled_reader import drawing as d


@torch.inference_mode()
def test_drawing_uses_only_restored_bytes(tmp_path):
    torch.manual_seed(191)
    net = PooledReader().eval()
    b, n = 2, 188
    keys = torch.tensor([36, 71, 0x28278])
    raw = keys[torch.randint(0, len(keys), (b, n))]
    sites = torch.stack([torch.randperm(n)[:168] for _ in range(b)])
    roles = torch.zeros_like(raw)
    roles.scatter_(1, sites[:, :144], d.prior.core.MASK)
    assert d.prior.GLYPH == 0
    x = torch.rand(b, n, 384)
    x[roles != 0] = 0
    valid = torch.ones_like(sites, dtype=torch.bool)
    labels = d.prior.core.law(raw.gather(1, sites))
    task = d.prior.core.Task(x, roles, sites, labels, torch.rand(b, 168, 256), valid, valid)
    file = tmp_path / "written.png"
    bank = d.prior.Dictionary(torch.randint(0, 256, (len(keys), 256), dtype=torch.uint8))
    data = d.images(net, task, raw.numpy(), file, keys, bank, raw.device)
    digits, _ = d.prior.modes(net.name(d.prior.unpack(file.read_bytes()).float() / 255))
    assert np.array_equal(data["network"], d.prior.ordinal(digits).numpy())
    assert d.summarize(data, True)["visible"]["n"] == 48
    # A false update in the old learned features has no route to the restored result.
    x[..., :128] = x[..., :128].flip(-1)
    check = d.images(net, task, raw.numpy(), tmp_path / "again.png", keys, bank, raw.device)
    assert np.array_equal(check["network"], data["network"])
    assert file.read_bytes() == (tmp_path / "again.png").read_bytes()
    data["target"][0, 0] = -3
    with pytest.raises(AssertionError):
        d.comparisons(data, check)


def test_retention_uses_original_denominators():
    target = np.ones((10, 168), dtype=np.int32)
    group = np.arange(10)
    ok = target.astype(bool)
    ok[:, 100:144] = False
    ref = dict(target=target, valid=ok, supported=ok, position=target, collection=group, network=target)
    net = target.copy()
    net[:3, :10] = 0
    net[:, 100:144] = 0
    net[:1, 144:152] = 0
    check = d.comparisons({**ref, "network": net}, ref)
    assert check["hidden"] == dict(n=1000, gains=0, losses=30, delta=-0.03, retained=True)
    assert not check["visible"]["retained"]
