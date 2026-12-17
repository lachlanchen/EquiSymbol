from types import SimpleNamespace

import pytest
import torch
from radial.stream_visual_quotation import Page, SIDE
from equisymbol.context_reader import ContextReader
from . import learning as l


def samples():
    torch.manual_seed(765)
    n = 32
    keys = torch.randint(1, 101, (3, n))
    sizes = torch.tensor([[3, 19], [6, 19], [4, 23]])
    keys[1, 6:25] = keys[0, 3:22]
    layout = torch.randint(0, 256, (3, n, SIDE), dtype=torch.uint8)
    bank = torch.randn((101, 384))
    spans = torch.tensor(
        [[[0, 3], [4, 11], [16, 19]], [[1, 4], [5, 6], [-1, -1]], [[-1, -1], [-1, -1], [-1, -1]]]
    )
    return Page(keys, layout, None, sizes), bank, spans


def test_conceal_entire_intervals_including_group_boundaries():
    page, bank, spans = samples()
    x, roles, keep, start, valid = l.conceal(page, bank, spans)
    assert start.tolist() == [[5, 9, 21], [9, 13, 0], [0, 0, 0]]
    assert torch.all(x[roles == l.MASK] == 0)
    assert torch.equal(valid, spans[..., 0] >= 0)
    assert (roles == l.MASK).sum(1).tolist() == [13, 4, 0]
    assert roles[0, 7].item() == l.MASK and roles[0, 8].item() == l.GLYPH
    # Replace just the true letters behind the masked words, and every layout signal.
    altered = page[0].clone()
    for i, iv in enumerate(spans):
        for a, b in iv:
            if int(a) >= 0:
                off = page.sizes[i, 0]
                altered[i, off + a : off + b] = 100
    other = Page(altered, 255 - page[1], None, page.sizes)
    for a, b in zip(l.conceal(page, bank, spans), l.conceal(other, bank, spans), strict=True):
        assert torch.equal(a, b)
    altered[0, 0] = 0
    assert not torch.equal(x, l.conceal(other, bank, spans)[0])
    spans[0, 1, 0] = 2
    with pytest.raises(RuntimeError):
        l.conceal(page, bank, spans)


def test_swapped_targets_no_fixed_points_no_unrelated_donors():
    v = torch.eye(3)[None].repeat(3, 1, 1)
    active = torch.tensor([[1, 1, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    for shift in (False, True):
        risk, cosine, valid = l.match(v, v, active, rotate=shift)
        assert risk.tolist() == ([1, 1, 0] if shift else [0, 0, 0])
        assert cosine.tolist() == ([0, 0, 0] if shift else [1, 1, 0])
        assert valid.tolist() == [True, True, False]


def book():
    return SimpleNamespace(
        inputs=torch.randn(1, 160, 384),
        roles=torch.full((1, 160), l.MASK, dtype=torch.long),
        sites=torch.arange(160).view(1, -1),
        targets=torch.zeros(1, 160, 3, dtype=torch.long),
        ink=torch.rand(1, 160, 256),
        valid=torch.ones(1, 160, dtype=torch.bool),
    )


@pytest.mark.parametrize("arm", l.MODES)
def test_frozen_skills_and_full_training_update(arm):
    page, bank, iv = samples()
    init = ContextReader().eval().requires_grad_(False)
    run = l.Training(init, arm)
    opt = run.optimizer()
    g = torch.tensor([[0], [96], [2]])
    routes = torch.tensor([[0, 96], [0, 96], [-1, -1]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0, 0]])
    batch = (page, g, 1)
    signals = (routes, weights, iv, torch.randn(3, 3, 128))
    assert run.net.size() == l.PARAMETERS - l.FREED
    original = dict(init.named_parameters())
    stats = l.update(run, opt, bank, batch, signals, 1, 2, lambda _: book(), l.book_reader(init))
    r = l.summarize(stats, 1)
    assert r["book_hidden"] == 144 and r["book_visible"] == 16
    assert r["pieces"] == (0 if arm == "direct" else 5)
    assert r["transfers"] == 2 and r["gradient"] > 0
    assert (r["predictor_norm"] > 0) == (arm != "direct")
    for key, param in run.net.named_parameters():
        assert param.requires_grad == bool(l.stage(key))
        if not l.stage(key):
            assert torch.equal(param, original[key])
        elif key.startswith("encoder.layers.") and "qkv" in key:
            assert not torch.equal(param, original[key])
