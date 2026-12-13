import numpy as np
import pytest
import torch

from radial.stream_dialogue_writer import Dialogue, VARIANTS, CHANNELS, OLD
from radial.stream_foreign_decode import Request
from radial.stream_foreign_words import FIRST
from radial.stream_local_words import Bound
from radial.stream_partner import OPEN, CLOSE
from research.stream_dialogue_data import serial


@pytest.fixture(scope="module")
def net():
    pytest.importorskip("transformers.models.qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    torch.manual_seed(111)
    cfg = Qwen3VLTextConfig(
        hidden_size=256,
        head_dim=64,
        intermediate_size=384,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
        rope_scaling={"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
        vocab_size=151648,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3VLTextModel(cfg).eval().requires_grad_(False)


def test_groups():
    v = np.arange(8239) % 227
    rows = serial(v)
    assert all(len(g) == 32 for g in rows if len(g) != 15)
    assert np.array_equal(np.sort(np.concatenate(rows)), np.arange(len(v)))
    assert all(np.all(np.diff(v[g]) >= 0) for g in rows)


def test_shared(net):
    def init(variant):
        torch.manual_seed(3)
        return Dialogue(net.config, variant)

    a, b, c = map(init, VARIANTS)
    for k, v in b.named_parameters():
        assert torch.equal(dict(a.named_parameters())[k], v)
    assert c.dim == CHANNELS and a.learned - c.learned == net.config.hidden_size * 96
    assert torch.equal(a.labels @ a.labels.T, net.config.hidden_size * torch.eye(128))
    assert torch.equal(a.embed(torch.zeros(1, 1, a.dim), noid=True).flatten(), a.sign)
    assert torch.equal(c.embed(torch.zeros(1, 1, c.dim), noid=True).flatten(), c.sign)


@pytest.mark.parametrize("variant", VARIANTS)
def test_causality_and_cache(net, variant):
    torch.manual_seed(2)
    m = Dialogue(net.config, variant)
    for layer in m.transfers.values():
        torch.nn.init.normal_(layer[-1].weight, std=0.01)
    bank = torch.randn(3, m.dim)
    # Match through one view. The last image is an exact repeat.
    bank[1, -CHANNELS : -CHANNELS + OLD] = bank[0, -CHANNELS : -CHANNELS + OLD]
    bank[:, :-CHANNELS] = torch.nn.functional.normalize(bank[:, :-CHANNELS], dim=-1)
    t = FIRST if not m.handles else 30
    rec = Bound((OPEN, 2, FIRST, 3, FIRST + 1, FIRST + 2, FIRST, 5), (t, 23, CLOSE), (0, 1, 2))
    q = Request.batch([rec], bank, "cpu", supervised=True)
    q.loss(net, m, use_field=True).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.compare.layers[-1].weight.grad.norm() > 0
    m.eval()
    with torch.inference_mode():
        s = m.states(net, q.ids, q.local)
        w = m.memory(q.local).retrieval()
        assert torch.equal(w[0, :, :-1], torch.tril(w[0, :, :-1], -1))
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))
        other = bank.clone()
        other[2] *= -1
        change = Request.batch([rec], other, "cpu", supervised=True)
        m2 = m.states(net, change.ids, change.local)
        torch.testing.assert_close(s[:, :5], m2[:, :5])
        assert not torch.allclose(s[:, 5], m2[:, 5])
        cache = {}
        m.states(net, q.ids[:, : len(rec.prompt)], q.local, cache=cache)
        at = torch.tensor([len(rec.prompt)])
        got = m.states(net, torch.tensor([[t]]), q.local, cache=cache, steps=at)
        torch.testing.assert_close(got[:, 0], s[:, at.item()], rtol=2e-5, atol=4e-6)
