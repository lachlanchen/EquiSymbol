"""Synthetic checks only. No document examples or trained weights are required."""

from io import BytesIO

from PIL import Image
import torch
from torch.nn.functional import cross_entropy
import pytest
import numpy as np

from equisymbol import one_field as f
from equisymbol.scan_reader import Field, Spatial
from equisymbol.visual_system import small_pen
from equisymbol import visual_features
from equisymbol import scan_vision


def synthetic(n, m):
    keys = torch.randint(1, 40, (2, n))
    keys[1, :m] = 0
    marks = torch.randint(256, (2, n, 18), dtype=torch.uint8)
    loc = torch.randint(-126, 128, (2, n, 5), dtype=torch.int8)
    sizes = torch.tensor([[m, n - m], [m, n - m - 3]])
    return Field(keys, marks, loc, sizes), torch.randn(40, 384)


@pytest.fixture
def doc():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        return f.Document(f.Body("deletion").eval().requires_grad_(False))


def test_parameters_are_unique(doc):
    reader = doc.base
    pars = tuple(doc.parameters())
    assert len({p.data_ptr() for p in pars}) == len(pars)
    assert sum(p.numel() for p in pars if p.requires_grad) == f.CORRECTIONS
    detector = scan_vision.Detector()
    camera = visual_features.Camera()
    assert detector.size() == 16205
    total = (
        reader.size()
        + small_pen.PARAMETERS
        + 2 * sum(p.numel() for p in camera.parameters())
        + detector.size()
        + f.CORRECTIONS
        + f.ROUTER
    )
    assert total == 21265143 and 100 * total < f.LARGE
    with pytest.raises(ValueError):
        f.Document(reader.train())


def test_thumbnail_sees_ink_not_filename():
    gate = f.Layout().eval()
    assert sum(p.numel() for p in gate.parameters()) == f.ROUTER
    assert gate.measure(Image.new("L", (160, 250), 255)) == gate(torch.zeros(1, 1, 96, 96)).item()
    image = Image.new("RGBA", (306, 200), (0, 0, 0, 0))
    assert not f.thumbnail(image).any()
    image.paste((0, 0, 0, 255), (0, 0, 153, 200))
    with BytesIO() as io:
        image.save(io, format="PNG")
        payload = io.getvalue()
    x = f.thumbnail(payload)
    assert np.all(x[:, :48] == 255) and not x[:, 48:].any()
    assert gate.measure(payload) == gate.measure(image)
    with pytest.raises(ValueError):
        gate.train().measure(image)


@torch.inference_mode()
def test_score_through_every_position(doc):
    doc.eval()
    plain = Spatial(doc.base, "original").eval()
    for n, m in ((7, 1), (53, 13), (192, 1), (959, 861), (960, 28)):
        batch, bank = synthetic(n, m)
        gold = plain(batch, bank)
        actual = doc(batch, bank)
        assert torch.equal(gold, actual)
        assert torch.isfinite(actual).any(1).all()
        assert torch.equal(doc.states(batch, bank), plain.states(batch, bank))


def test_only_the_corrections_can_learn(doc):
    doc.train()
    assert not any(module.training for module in doc.base.modules())
    added = doc.additional()
    assert len(added) == 15
    before = {key: p.detach().clone() for key, p in doc.base.named_parameters()}
    opt = torch.optim.AdamW(added.values(), lr=1e-3)
    batch, bank = synthetic(58, 11)
    target = torch.tensor([12 * 96 + 6, 18 * 96 + 1])
    with torch.no_grad():
        old = doc(batch, bank)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        cross_entropy(doc(batch, bank), target).backward()
        opt.step()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad) > 0
        for p in added.values()
    )
    assert all(p.grad is None and torch.equal(p, before[k]) for k, p in doc.base.named_parameters())
    assert not torch.equal(doc(batch, bank), old)
    assert not torch.equal(doc(batch, bank), doc(batch._replace(xy=batch.xy * 0), bank))
    copy = f.Document(doc.base).assign(added)
    assert copy.base is doc.base and torch.equal(doc(batch, bank), copy(batch, bank))
    with pytest.raises(ValueError):
        copy.assign({**added, "base.length": doc.base.length})
    with pytest.raises(ValueError):
        copy.assign({**added, "length": torch.zeros(1)})
    with pytest.raises(ValueError):
        copy.assign({**added, "length": torch.full_like(doc.length, torch.nan)})
