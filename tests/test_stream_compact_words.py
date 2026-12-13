import pytest
import torch
from torch.nn import functional as F
from radial.stream_codec import START, USER, ASSISTANT, END, V
from radial.stream_language import LanguageConfig, StreamLM
from radial.stream_precision import Dot, PackedLM, PackedDecoder
from radial.stream_mix_decode import Prompt, Decoder
from radial.stream_compact_words import Vocabulary
from radial.stream_interleaved import Adapter
from radial.stream_local_words import Bound


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(8804)
    config = LanguageConfig(width=128, heads=4, kv=2, depth=4, hidden=192, tail=12288, tail_rank=64)
    base = StreamLM(config).eval().requires_grad_(False)
    return PackedLM(config, "int8", Dot(), base).check()


def test_dictionary(net):
    d = PackedDecoder(net, None)
    tab = Vocabulary(PackedDecoder(net, None))
    words = torch.tensor([[START, USER, 0, 115, 4095, 4096, 10311, 16383, END]])
    direct = d.embed(words)
    assert torch.equal(F.embedding(words, tab), direct)
    assert torch.equal(F.linear(direct, tab[: END + 1]), d.readout(direct)[..., : END + 1])
    with pytest.raises(ValueError):
        F.embedding(words, tab, max_norm=1)
    with pytest.raises(ValueError):
        _ = tab[:V]


def test_no_adapter(net):
    model = Adapter(net.cfg).requires_grad_(False).eval()
    tab = Vocabulary(PackedDecoder(net, None))
    x = torch.tensor([[START, USER, 125, 15555, END, ASSISTANT]])
    hidden = model.states(net, tab, x)
    assert torch.equal(hidden, net.states(x))
    assert torch.equal(model.score(tab, hidden[:, -1]).words, net(x, last=True)[:, 0, : END + 1])


def test_feedback_and_padding(net):
    tab = Vocabulary(PackedDecoder(net, None))
    a = Adapter(net.cfg, 32).requires_grad_(False).eval()
    # Force image predictions on random fixture weights only.
    a.eyes.gate.weight.zero_()
    a.eyes.gate.bias.fill_(60)
    rows = [
        Bound((START, USER, V, 1, V + 1, V, END, ASSISTANT), (), (2, 1)),
        Bound((START, USER, V, END, ASSISTANT), (), (0,)),
    ]
    p = Prompt.from_bound(rows, "cpu", torch.randn(3, 32))
    outputs = []

    def echo(_, actions, ended):
        outputs.append(tuple(map(int, actions.tolist())))
        return actions

    model = Decoder(net, a, tab)
    got = model.generate(p, 4, wire=echo)
    assert len(outputs) == 4 and list(zip(*outputs)) == got
    assert set(got[0]) <= {V, V + 1} and got[1] == (V,) * 4
    with pytest.raises(ValueError, match="changed"):
        model.generate(p, 4, wire=lambda i, y, z: y - 1)
