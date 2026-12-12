import pytest
import torch
from radial.stream_codec import START, USER, ASSISTANT, END, V
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_local_words import Bound
from radial.stream_mix_decode import Decoder, Prompt
from radial.stream_interleaved import Adapter, Scores, Occurrences, walsh_basis


def body():
    torch.manual_seed(744100)
    net = StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=64))
    return net.double().eval().requires_grad_(False)


def prompts():
    return [
        Bound((START, USER, V, 1, V + 1, END, ASSISTANT), (), (3, 6)),
        Bound((START, USER, V, 10, V + 1, 11, V + 2, V, END, ASSISTANT), (), (4, 5, 6)),
    ]


def visual(g):
    # Exercise nontrivial updates and image transfers.
    model = Adapter(g.cfg, 8).double()
    with torch.no_grad():
        for p in model.parameters():
            if torch.count_nonzero(p) == 0:
                p.normal_(std=0.045)
    return model


def test_identity_and_budget():
    g = body()
    adap = Adapter(g.cfg).double()
    ids = torch.randint(END, (4, 12))
    assert torch.equal(g.states(ids), adap.states(g, g.dic(), ids))
    cfg = LanguageConfig(depth=16, heads=10, kv=5, width=640, hidden=1728)
    assert Adapter(cfg).learned == 409600
    assert Adapter(cfg, 1024).learned <= 1_500_000


def test_relabel_and_no_future():
    g = body()
    a = visual(g)
    b = torch.randn(7, 8, dtype=torch.float64)
    p = Prompt.from_bound(prompts(), "cpu", b)
    occ = p.occurrences
    x = a.states(g, g.dic(), p.tokens, occ)
    # The bank is not an absolute-id embedding. Permuting both inputs and
    # object addresses must leave states and occurrence logits intact.
    rev = torch.tensor([2, 1, 0])
    change = torch.where(p.tokens >= V, 2 * V + 2 - p.tokens, p.tokens)
    q = Occurrences(occ.index, occ.present, rev[occ.objects], occ.features.flip(1))
    y = a.states(g, g.dic(), change, q)
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    for j in [2, 4, 6]:
        # Altering one future key and its embedding cannot change earlier states.
        ids = p.tokens[1:, :].clone()
        ids[0, j] = V + (int(ids[0, j]) - V + 1) % 3
        single = Occurrences(
            occ.index[1:], occ.present[1:], ids.gather(1, occ.index[1:]) - V, occ.features[1:]
        )
        z = a.states(g, g.dic(), ids, single)
        torch.testing.assert_close(x[1, :j], z[0, :j], atol=1e-14, rtol=1e-14)
        assert not torch.equal(x[1, j], z[0, j])


def test_loss_and_gradients():
    g = body()
    a = visual(g)
    bank = torch.randn(7, 8, dtype=torch.float64)
    p = Prompt.from_bound(prompts(), "cpu", bank)
    x = a.states(g, g.dic(), p.tokens, p.occurrences)
    ids = torch.tensor([0, 0, 1, 1, 1])
    t = x[ids, p.lengths[ids] - 1]
    y = torch.tensor([END, V + 1, V, V + 2, 2])
    losses = []
    gradients = []
    for field in (False, True):
        keys = a.keys(x, p.occurrences, use_field=field)
        s = a.score(g.dic(), t, keys, ids)
        u = s.loss(y)
        expected = []
        for i, ans in enumerate(y):
            prob = s.gate[i].sigmoid()
            if ans >= V:
                weights = s.slots[i].softmax(-1)
                match = s.ids[i] == ans - V
                expected.append(-(prob * weights[match].sum()).log())
            else:
                expected.append(-((1 - prob) * s.words[i].softmax(-1)[ans]).log())
        torch.testing.assert_close(u, torch.stack(expected), rtol=1e-12, atol=1e-12)
        losses.append(u)
        gradients.append(torch.autograd.grad(u.mean(), tuple(a.parameters()), retain_graph=not field))
    torch.testing.assert_close(*losses, rtol=1e-12, atol=1e-12)
    for p, q in zip(*gradients, strict=True):
        assert torch.isfinite(p).all() and torch.isfinite(q).all()
        torch.testing.assert_close(p, q, rtol=1e-10, atol=1e-12)
    assert g.dic.main.grad is None


def test_route_mode_and_ties():
    # Strongest single route loses to the sum of the two copies.
    s = Scores(
        torch.zeros(2, 5),
        torch.tensor([0.0, 30.0]),
        torch.tensor([[0.3, 0.4, 0.3], [0.25, 0.25, 0.5]]).log(),
        torch.tensor([[0, 1, 0], [1, 1, 0]]),
    )
    ids, values = s.best()
    assert ids.tolist() == [V, V]
    torch.testing.assert_close(values.exp(), torch.tensor([0.3, 0.5]))
    t = Scores(
        torch.tensor([[0.0]]), torch.zeros(1), torch.zeros(1, 1), torch.zeros(1, 1, dtype=torch.long)
    )
    assert int(t.best()[0]) == 0


def test_balanced_basis():
    for k in [1, 3, 4, 7, 8, 13, 32, 127, 128]:
        basis = walsh_basis(k, torch.tensor(0.0, dtype=torch.double))
        assert basis.size(0) == k and basis.size(1) > k
        torch.testing.assert_close(basis.sum(1), torch.zeros(k, dtype=torch.double))
        torch.testing.assert_close(basis @ basis.T, torch.eye(k, dtype=torch.double))
        assert basis.abs().unique().numel() == 1


def test_cache_and_edit():
    g = body()
    a = visual(g).eval()
    bank = torch.randn(7, 8, dtype=torch.float64)
    d = Decoder(g, a)
    p = Prompt.from_bound(prompts(), "cpu", bank)
    original = []
    history = [[], []]

    def observe(t, keys, scores, action, prob):
        for j, rec in enumerate(prompts()):
            u = Prompt.from_bound([rec], "cpu", bank)
            seq = torch.tensor([list(rec.prompt) + history[j]])
            rows = a.states(g, g.dic(), seq, u.occurrences)
            k = a.keys(rows, u.occurrences)
            expected = a.score(g.dic(), rows[:, -1], k)
            torch.testing.assert_close(scores.words[j], expected.words[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(scores.gate[j], expected.gate[0])
            torch.testing.assert_close(
                scores.slots[j, : len(rec.positions)], expected.slots[0], atol=1e-12, rtol=1e-12
            )
            history[j].append(int(action[j]))
        original.append(scores.field)

    direct = d.generate(p, 8, field=False)
    by_field = d.generate(p, 8, observe=observe)
    assert by_field == direct == list(map(tuple, history))
    assert len(original) == 8

    # All directions stay available under a field intervention.
    def last(t, keys, field):
        return 100 * keys.basis[torch.tensor([1, 2])]

    with torch.no_grad():
        a.eyes.gate.weight.zero_()
        a.eyes.gate.bias.fill_(100)
    changed = d.generate(p, 3, edit=last)
    assert changed == [(V + 1,) * 3, (V + 2,) * 3]
    with pytest.raises(ValueError):
        d.generate(p, 4, edit=lambda t, k, f: f + float("nan"))
    with pytest.raises(ValueError):
        d.generate(p, 4, wire=lambda t, k, ended: k + 1)


def test_occlusion():
    g = body()
    d = Decoder(g, visual(g).eval())

    def scores():
        obs = []

        def capture(t, k, s, a, p):
            obs.append(s.slots)

        d.generate(
            Prompt.from_bound(prompts(), "cpu", torch.randn(7, 8, dtype=torch.double)),
            3,
            hide=True,
            observe=capture,
        )
        return torch.stack(obs)

    torch.testing.assert_close(scores(), scores(), rtol=0, atol=0)
