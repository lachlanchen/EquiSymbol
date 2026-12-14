import torch
import numpy as np
import pytest

from radial import stream_glyph_states as x
from radial import stream_pointer_attention as attn
from radial.stream_image_pointer import Page, Pointer, marginal
from radial.stream_state_pointer import Selector
from radial.stream_language import LanguageConfig, StreamLM


def test_states_follow_byte_ownership_even_for_irregular_sequences():
    states = torch.tensor([[[9.0], [5.0], [3.0], [11.0], [15.0]], [[12.0], [0.0], [4.0], [15.0], [7.0]]])
    # Two and one bytes of a CJK mark, then two characters in a single subword
    terms = [("目Ab", np.array([0, 0, 1, 2, 2])), ("𠮷日", np.array([0, 1, 1, 2, 3, 3, 3]))]
    y = x.align(states, terms)
    torch.testing.assert_close(y.flatten(), torch.tensor([23 / 3, 3, 3, 4, 15.0]))
    with pytest.raises(ValueError):
        x.align(states, terms[:-1])


def small():
    torch.manual_seed(13)
    return StreamLM(
        LanguageConfig(
            width=640, heads=10, kv=2, depth=16, repeat=7, hidden=16, context=24, vocabulary=45
        )
    ).eval()


@torch.no_grad()
def test_single_pass_observes_the_same_logits_attention_and_activations():
    net = small()
    ids = torch.randint(45, (2, 7))
    last = torch.tensor([3, 6])
    a, mid, p = x.forward(net, ids, last)
    assert len(torch.unique(torch.tensor(x.CHOSEN))) == 128
    assert all(not m._forward_hooks for m in net.modules())
    torch.testing.assert_close(a, attn.native_rows(net, ids, last), rtol=0, atol=0)
    truth = net(ids)[torch.arange(2), last].float().softmax(-1)
    torch.testing.assert_close(p, truth, rtol=1e-4, atol=2e-6)
    z = net.dic()[ids]
    check = []
    for index, block in enumerate(net.route):
        z = net.layers[block](z, net.cs[:, :7], None, index)
        if index + 1 in x.PLANES:
            norm = (z - z.mean(-1, keepdim=True)) / z.std(-1, correction=0, keepdim=True)
            check.append(norm[:, :, list(x.CHOSEN)])
    torch.testing.assert_close(mid, torch.cat(check, -1))


def test_controlling_new_features_recovers_the_original_scores():
    torch.manual_seed(52)
    k = torch.randint(0, 8, (2, 22))
    layout = torch.randint(0, 256, (2, 22, 48), dtype=torch.uint8)
    info = torch.randint(0, 256, (2, 22, x.TOTAL), dtype=torch.uint8)
    sizes = torch.tensor([[5, 15], [2, 20]])
    bank = torch.randn(8, 384)
    p = Page(k, layout, info, sizes)
    native = Pointer("native").eval()
    original = native(Page(k, layout, info[:, :, :160], sizes), bank)
    layers = []
    for arm in ("symbol", "context", "combined"):
        layer = Selector(arm).eval()
        layer.load_state_dict(native.state_dict())
        controlled = layer(p, bank, omit=("symbol", "context"))
        torch.testing.assert_close(controlled, original, rtol=0, atol=0)
        scores = layer(p, bank)
        assert not torch.equal(scores, original)
        marginal(scores, scores.argmax(1, keepdim=True)).sum().backward()
        grad = layer.mass.weight.grad
        assert ((grad[:, 160:416] != 0).any().item()) == layer.has_context
        assert ((grad[:, 416:] != 0).any().item()) == layer.has_symbol
        layers.append(layer)
    for other, remove in zip(layers, ("context", "symbol")):
        torch.testing.assert_close(other(p, bank), layers[-1](p, bank, omit=(remove,)), atol=0, rtol=0)


def test_quantization_does_not_wrap_and_zero_mass_is_legal():
    values = torch.zeros(4, x.TOTAL)
    values[:, 160] = torch.tensor([9.0, -9.0, 0.26, 0.0])
    values[:, 416] = torch.tensor([0.0, 0.5, 1.0, 2**-20])
    data = x.code(values)
    assert data[:, 160].tolist() == [252, 4, 136, 128]
    assert data[:, 416].tolist() == [255, 8, 0, 160]
