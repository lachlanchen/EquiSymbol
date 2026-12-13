import pytest
import torch

from radial.stream_codec import V, END
from radial.stream_local_words import Message, Line, Bound
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_interleaved import walsh_basis
from radial.stream_mix_decode import Decoder
from radial.stream_neighbor import bind, pack, dispatch, fuse, basis, PageReader, CHANNELS
from radial.stream_match_router import Router


def lexicon(word):
    return list(word.encode())


def ref(length=6, same=False):
    j = 2 if same else length
    message = Message(Line(("read", j, "?")), Line(tuple(range(length))), Line((1,)))
    chosen = bind(message, lexicon)
    if length <= 126:
        assert chosen == message.bind(lexicon)
    return chosen


def test_field_and_wide_binding():
    small = torch.zeros(1)
    for n in (1, 5, 16, 30, 127, 128, 129, 381, 540, 989):
        x = basis(n, small)
        assert x.sum(1).abs().max() < 1e-5
        torch.testing.assert_close(x @ x.T, torch.eye(n), rtol=1e-6, atol=1e-6)
        if n <= 128:
            assert torch.equal(x, walsh_basis(n, small))
    refs = [ref(344), ref(2, True), ref()]
    z = pack(refs, torch.randn(400, CHANNELS), None, teach=True)
    assert z.occurrences.present.sum(-1).tolist() == [345, 3, 7]
    # A supplied answer cannot become a query key.
    assert (z.occurrences.index.amax(-1) < z.lengths).all()
    with pytest.raises(ValueError):
        pack(refs, torch.randn(400, CHANNELS), None)
    with pytest.raises(ValueError):
        bind(Message(Line((0,)), Line(tuple(range(1024)))), lexicon)


def test_shifts_do_not_wrap_or_cross_padding():
    x = torch.tensor([[0.5, 0.2, 0.1, 0], [0, 0.6, 0, 0], [0.0, 0.2, 0.2, 0.6]])
    live = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    for step in range(-2, 3):
        w = torch.zeros(3, 5)
        w[:, step + 2] = 0.5
        d = dispatch(x, w, live)
        for j, row in enumerate(d):
            for k, mass in enumerate(row):
                expected = 0.5 * x[j, k - step] if live[j, k] and 0 <= k - step < 4 else 0.0
                assert mass == expected


def test_fallback_and_gradient():
    live = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    a = torch.tensor([[-1000.0, 0.2, 0.0, 1.0], [0.5, 2.0, 3.0, 4.0]], requires_grad=True)
    u = torch.tensor([[0.1, 0.4, 0.0, 0.0], [0.99, 0, 0, 0]], requires_grad=True)
    out = fuse(a, u, live)
    base = a.masked_fill(~live, -torch.inf).softmax(-1)
    torch.testing.assert_close(out.exp(), u + (1 - u.sum(1, keepdim=True)) * base)
    (-out[:, 0].mean() - out[1, 1]).backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(u.grad).all()
    torch.testing.assert_close(fuse(a, torch.zeros_like(a), live).exp(), base)


def fixture(shift):
    torch.manual_seed(841501)
    lm = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=512))
        .eval()
        .requires_grad_(False)
    )
    eye = PageReader(lm.cfg, shift)
    gate = Router().eval().requires_grad_(False)
    bank = torch.randn(144, CHANNELS)
    return lm, eye, gate, bank


@pytest.mark.parametrize("shift", [True, False])
def test_full_loss_and_field_feedback(shift):
    lm, eye, gate, bank = fixture(shift)
    inputs = [ref(136), ref(10, True)]
    batch = pack(inputs, bank, gate, teach=True)
    owner = torch.tensor([0, 0, 1, 1])
    target = torch.tensor([V + 1, END, V + 1, END])
    t = batch.lengths[owner] - 1 + torch.tensor([0, 1, 0, 1])
    states = eye.states(lm, lm.dic(), batch.tokens, batch.occurrences)
    losses = []
    for flag in [False, True]:
        keys = eye.keys(states, batch.occurrences, use_field=flag)
        result = eye.score(lm.dic(), states[owner, t], keys, owner)
        losses.append(result.loss(target))
    torch.testing.assert_close(*losses, atol=2e-5, rtol=2e-6)
    losses[0].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in eye.parameters())
    assert not any(p.grad is not None for p in gate.parameters())
    if shift:
        assert eye.displacement.mix.weight.grad.abs().sum() > 0
        assert eye.displacement.anchor.weight.grad.abs().sum() > 0
    pure = pack([Bound(b.prompt, (), b.objects) for b in inputs], bank, gate)
    decode = Decoder(lm, eye.eval())
    assert decode.generate(pure, 4, field=True) == decode.generate(pure, 4, field=False)
    out = decode.generate(pure, 3, hide=True)
    assert len(out) == 2


def test_seeded_change_before_output():
    lm, eye, gate, bank = fixture(True)
    x = ref()
    b = pack([Bound(x.prompt, (), x.objects)], bank, gate)
    states = eye.states(lm, lm.dic(), b.tokens, b.occurrences)
    keys = eye.keys(states, b.occurrences, use_field=True)
    with torch.no_grad():
        eye.eyes.gate.weight.zero_()
        eye.eyes.gate.bias.fill_(100.0)
    for j in range(7):
        out = eye.score(lm.dic(), states[:, -1], keys, edit=lambda f: keys.basis[[j]] * 8)
        assert out.best()[0].item() == V + j
