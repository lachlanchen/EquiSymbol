"""Physical order, hidden marks, no lexical side channels and state transfer."""

import torch
import pytest

from equisymbol.phrase_reader import Field, Reader as Base
from equisymbol.visible_language import Reader, tile, gather
from equisymbol.evidence_reader import EvidenceReader
from .learning import Run, holes, transport, distance


def basic(batch=4):
    torch.manual_seed(123)
    sizes = torch.tensor([[4, 19], [5, 19]] * (batch // 2))
    owner = torch.arange(24)[None, :].expand(batch, -1) // 2 + 1
    words = torch.randint(5, 49, (batch, 14))
    layout = torch.rand(batch, 24, 18)
    optical = torch.randn(batch, 24, 384)
    return Field(words, owner, optical, layout, sizes)


@pytest.mark.parametrize("width", [2, 17, 319, 960])
def test_all_splits(width):
    sizes = torch.tensor([[n, width - n] for n in range(1, width)])
    g = tile(sizes, width)
    element = torch.arange(width)[None, :, None].expand(len(sizes), -1, -1)
    grid = gather(element, g).squeeze(-1)
    assert torch.equal(grid[g.valid], element.flatten())
    assert g.roles.shape[1] <= 325
    j = torch.arange(g.roles.shape[1])[None, :, None].expand_as(grid)
    assert torch.equal(j[g.valid], g.owner[g.active])
    assert (g.owner.gather(1, sizes[:, 0:1]) - g.owner.gather(1, sizes[:, 0:1] - 1) == 3).all()
    assert torch.equal(g.marks & 1023, g.owner)
    assert (g.roles.eq(3) == g.valid.any(-1)).all()
    assert (g.roles.eq(2).sum(1) == 3).all()


def test_zeros_and_holes():
    sizes = torch.tensor([[1, 2], [7, 56], [4, 40], [20, 1]] * 9)
    g = tile(sizes, 72)
    covered, mask = holes(g, sizes, torch.Generator().manual_seed(617511))
    assert mask.any() and not mask[~g.active].any()
    assert not (mask & (torch.arange(72)[None, :] < sizes[:, :1])).any()
    assert torch.equal(g.valid & covered[..., None], gather(mask[..., None], g).squeeze(-1))
    assert (g.owner[~g.active] == 0).all()


def test_pullback_and_minimum():
    torch.manual_seed(124)
    sizes = torch.tensor([[2, 11]])
    # Arbitrary teacher runs need not have length three.
    j = torch.tensor([[1, 1, 4, 4, 5, 5, 5, 5, 6, 6, 7, 7, 8, 0]])
    x = torch.randn(1, 9, 17, requires_grad=True)
    g = tile(sizes, j.size(1))
    target = transport(x, j, sizes)
    assert not target.requires_grad
    alt = transport(x, j, sizes, move=True)
    assert torch.allclose(alt[0, 2:13], target[0, 2:13].roll(-5, 0), atol=2e-6)
    mean = gather(target, g).sum(2) / g.valid.sum(2, keepdim=True).clamp_min(1)
    mask = torch.arange(14)[None, :].ge(2) & g.active
    test = torch.randn_like(mean, requires_grad=True)
    optimum = distance(mean, g, target, mask)
    excess = distance(test, g, target, mask) - optimum
    expectation = distance(test, g, mean.gather(1, g.owner[..., None].expand_as(target)), mask)
    torch.testing.assert_close(excess, expectation)
    (grad,) = torch.autograd.grad(excess - expectation, test)
    assert grad.abs().max() < 2e-6
    assert distance(test, g, target, mask & False).item() == 0


def test_no_lexicon_even_at_unknown_ids():
    f = basic()
    earlier = Base(50).eval()
    net = Reader(50).start_from(earlier.state_dict()).eval()
    early = earlier(f)
    assert torch.equal(early, net(f))
    grid = Reader().eval()
    grid.load_state_dict({k: t for k, t in net.state_dict().items() if not k.startswith("book.")})
    assert grid.inventory()["assignments"] == 0
    assert not any("book." in k for k in grid.state_dict())
    o = net.images(f.optics, f.layout, f.sizes)
    assert torch.equal(o, grid(f))
    poisoned = f._replace(words=f.words * 123456, marks=f.marks * 123456)
    assert torch.equal(o, grid(poisoned))
    moved = poisoned._replace(optics=f.optics.roll(1, 1))
    assert not torch.equal(grid(moved), o)


def test_training():
    f = basic(16)
    teacher = EvidenceReader(50, 12).eval().requires_grad_(False)
    common = Base(50)
    optdata = f, torch.tensor([[96], [192]] * 8), 8
    net = Reader(50, train_projection=True).start_from(common.state_dict())
    run = Run.create("predict", net, teacher)
    with pytest.raises(ValueError):
        net.inventory()
    for i in (1, 2, 3):
        table = run.update(optdata, torch.ones(16), i, 3)
        assert torch.isfinite(table).all()
        if i == 1:
            assert net.triples.roles.grad is None and net.book.centers.grad is not None
            assert table[-1] == 0
        else:
            assert net.book.centers.grad is None and net.triples.roles.grad is not None
            assert net.predict.weight.grad.norm() > 0 and table[-1] > 0
    assert not any(p.grad is not None for p in teacher.parameters())


def test_export_and_independent_grid(tmp_path):
    from equisymbol.grid_reader import GridExecution
    from . import train
    import numpy as np

    w = basic()
    model = Reader(49, train_projection=True)
    file = tmp_path / "reader.safetensors"
    joint = train.export(model, file)
    raw = train.load_file(str(file))
    assert not any(k.startswith(("book.", "predict.")) for k in raw)
    optical = Reader().eval().requires_grad_(False)
    optical.load_state_dict(raw)
    a = GridExecution(joint)
    b = GridExecution(optical)
    assert not optical.inventory()["assignments"]
    assert joint.inventory()["assignments"] > 0

    class Unexpected:
        def __len__(self):
            raise AssertionError("Read a lexical property")

    x = w.optics[0, :23]
    structure = w.layout[0, :23].numpy()
    assert a(Unexpected(), x, structure, 4) == b(None, x, structure, 4)
    erased = GridExecution(optical, blind=True)
    assert erased(None, x, structure, 4) == erased(None, torch.randn_like(x), np.ones_like(structure), 4)
    with pytest.raises(FileExistsError):
        train.export(model, file)
