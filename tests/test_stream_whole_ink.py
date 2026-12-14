import math
import pytest
import torch
from radial.stream_whole_ink import Paint, Writer, WIDTH, MAXIMUM, DIRECT, FAN
from radial import stream_cursive as paired


@pytest.mark.parametrize("size", [65, 72, 319, 320, 321, 998, 34618, MAXIMUM])
def test_uniform_with_last_short_block(size):
    m = Paint(size).eval()
    assert sum(p.numel() for p in m.parameters()) == 50688
    h = torch.zeros(1, 1, WIDTH)
    ref = m.partition(h).exp()
    assert ref.shape == (1, 1, size)
    torch.testing.assert_close(ref, torch.full_like(ref, 1 / size), rtol=2e-6, atol=0.0)
    win = m.choose(h)
    assert win.index.item() == 0
    assert abs(win.logp.item() + math.log(size)) < 2e-6
    assert win.visited.item() == m.groups


def test_all_partial_block_zero_ties():
    m = torch.zeros((1, WIDTH))
    for r in range(1, 257):
        decision = Paint(64 + 256 * 10 + r).eval().choose(m)
        assert int(decision.index) == 0


def test_exact_distribution_and_pullback():
    torch.manual_seed(8123240)
    m = Paint(770)
    h = torch.randn(3, 4, WIDTH, requires_grad=True)
    truth = torch.tensor([[0, 1, 47, 64], [65, 66, 769, 255], [319, 320, 510, 576]])
    p = m.partition(h)
    torch.testing.assert_close(p.exp().sum(-1), torch.ones_like(h[..., 0]))
    expected = -p.gather(-1, truth[..., None]).squeeze(-1)
    got, _, _ = m.study(h, truth)
    torch.testing.assert_close(got, expected)
    variables = (h, *m.parameters())
    for a, b in zip(
        torch.autograd.grad(got.sum(), variables),
        torch.autograd.grad(expected.sum(), variables),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        assert a.isfinite().all() and a.abs().max() > 0


@pytest.mark.parametrize("size", [65, 321, 998, 34618])
def test_complete_mode_is_recoverable(size):
    torch.manual_seed(731 + size)
    net = Paint(size).eval()
    hidden = torch.randn(3, 4, WIDTH) * 6
    scores = net.partition(hidden)
    maxi, idx = scores.max(-1)
    full = net.choose(hidden, exhaust=True)
    fast = net.choose(hidden)
    assert torch.equal(fast.index, full.index)
    assert torch.equal(fast.logp, full.logp)
    assert fast.visited.sum() < full.visited.sum()
    assert torch.equal(fast.index, idx)
    torch.testing.assert_close(fast.logp, maxi, atol=4e-6, rtol=5e-6)


def test_most_likely_branch_can_lose():
    layer = Paint(320).eval()
    with torch.no_grad():
        layer.root.weight.zero_()
        layer.project.weight.zero_()
        layer.root.weight[21, 0] = 1
    state = torch.zeros(1, WIDTH)
    state[0, 0] = 1
    assert layer.first(state).argmax(-1).item() == DIRECT
    assert layer.choose(state).index.item() == 21


def test_earliest_equal_members_and_skipping():
    layer = Paint(64 + 2 * FAN).eval()
    with torch.no_grad():
        layer.root.weight.zero_()
        layer.project.weight.zero_()
        layer.root.weight[64:, 0] = 7
    state = torch.zeros(1, WIDTH)
    state[0, 0] = 1
    assert layer.choose(state).index.item() == 64
    with torch.no_grad():
        layer.root.weight[9:11, 0] = 20
    answer = layer.choose(state)
    assert answer.index.item() == 9 and answer.visited.item() == 0
    assert answer.index.item() == layer.choose(state, exhaust=True).index.item()


def test_backbone_and_ink_are_separate():
    raw = torch.arange(65, dtype=torch.uint8)[:, None].expand(65, 256)
    torch.manual_seed(8144)
    base = paired.Cursive()
    torch.manual_seed(8144)
    model = Writer(raw).eval()
    assert model.sizes()["total"] == 544774
    assert "pictures" not in model.state_dict()
    previous = base.state_dict()
    for key, tensor in model.state_dict().items():
        if not key.startswith("palette."):
            assert torch.equal(previous[key], tensor)
    h = torch.randn(4, 1, WIDTH)
    assert torch.equal(model.paint(model.stroke(h)), raw[model.palette.choose(h).index].float() / 255)
    with pytest.raises(ValueError):
        model.names(raw)
    with pytest.raises(ValueError):
        Writer(torch.cat([raw, raw[:1]]))
