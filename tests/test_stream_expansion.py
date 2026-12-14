"""Reading without a character inventory at the language entrance."""

import itertools
import numpy as np
import pytest
import torch
from radial.stream_expansion import Expansion, Rows, address, MODES, GROUP, directions
from radial.stream_codec import StreamCodec, LIMIT
from research.prepare_stream_expansion import join, base
from research.stream_expansion_loss import objective


def test_each_utf8_start_survives_in_order():
    samples = ["the reader", "𒀀", "一", "e\u0301", "❤️", "👩‍💻", "a" * 192, ""]
    codec = StreamCodec.load(base.CODE)
    with pytest.raises(ValueError):
        join(samples, codec, [])
    good = samples[:-1]
    y, n, lens = join(good, codec, range(len(good)))
    assert np.array_equal(y.astype(bool).sum(1), n)
    assert len(set(n.tolist())) >= 3 and n.max() == GROUP and n.min() == 0
    assert np.array_equal(lens, [len(codec.encode(x)) for x in good])
    assert codec.decode((y[y != 0] - 1).tolist()) == "".join(good)


def test_any_two_field_lines_suffice():
    code = address(torch.arange(LIMIT))
    for a, b in itertools.combinations(range(4), 2):
        assert (code[:, a] * 131 + code[:, b]).unique().numel() == LIMIT


@pytest.mark.parametrize("mode", MODES)
def test_masked_padding_inert_and_recoverable(mode):
    torch.manual_seed(163)
    net = Expansion(mode).eval()
    d = directions(torch.randn(LIMIT, 640)) if mode == "tied" else None
    x = torch.randn(2, 12, 384)
    k = torch.arange(12)[None, :] < torch.tensor([[8], [12]])
    with torch.no_grad():
        net.count.weight.zero_()
        net.count.bias.zero_()
        net.count.bias[2] = 1.0
        count, pos, logits = net(x, k, d)
        assert torch.equal(count, 2 * k) and pos.shape == (40, 3)
        assert torch.equal(pos[:, 2], torch.arange(40) % 2)
        assert logits.shape == (40, LIMIT)
        old = x.clone()
        x[~k] = torch.randn_like(x[~k]) * 1000
        torch.testing.assert_close(net(x, k, d)[2], logits)
        x[0, 0] = 0.0
        assert not torch.allclose(net(x, k, d)[2], logits)
        torch.testing.assert_close(net(old[:1, :8], k[:1, :8], d)[2], logits[:16], atol=1e-4, rtol=1e-4)
        net.count.bias[0] = 2.0
        assert net(x, k, d)[2].shape == (0, LIMIT)
    # A masked image inside the piece still occupies its physical space.
    x.requires_grad_(True)
    y = torch.randint(1, LIMIT + 1, (2, 12, 4))
    mask = k.clone()
    mask[0, 0] = False
    loss, stats = objective(net, x, k, mask, y, d, False)
    assert stats[0] == 19 and stats[3] == 76
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all() and not x.grad[~k].any()
    assert all(p.grad is not None for p in net.parameters())


def test_controls_never_proposed_and_dictionary_frozen():
    table = torch.randn(16384, 640, requires_grad=True)
    d = directions(table)
    assert d.size(0) == LIMIT and not d.requires_grad
    h = Rows("tied")
    with pytest.raises(ValueError):
        h(torch.zeros(1, 256))
    with pytest.raises(ValueError):
        h(torch.zeros(1, 256), table[:LIMIT])
    with pytest.raises(ValueError):
        directions(torch.zeros_like(table))
    with pytest.raises(ValueError):
        Rows("projected")(torch.zeros(1, 256), d)
