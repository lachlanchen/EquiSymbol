import torch
import pytest
from radial.stream_illustrate import Edition, Copy, Session
from radial.stream_interleaved import Adapter, Scores
from radial.stream_codec import V, START, END, USER, PICTURE, ASSISTANT, PAD
from radial.stream_language import StreamLM, LanguageConfig
from radial.stream_local_words import Bound
from radial.stream_mix_decode import Prompt
from research.train_stream_interleaved import Batch


def sample(copy=True):
    torch.manual_seed(158)
    g = (
        StreamLM(LanguageConfig(width=24, heads=3, kv=1, hidden=32, depth=4, repeat=1, context=64))
        .eval()
        .requires_grad_(False)
    )
    a = Edition(g.cfg, Adapter(g.cfg, 8), copy=copy)
    return g, a


def test_probability_pool_and_end():
    raw = Scores(torch.zeros(1, END + 1))
    weights = Copy(
        torch.zeros(1),
        torch.zeros(1, 5),
        torch.tensor([[2, 3, 3, 2, 3]]),
        torch.ones((1, 5), dtype=torch.bool),
    )
    scores = weights.combine(raw)
    probs = scores.words.exp()
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    assert torch.allclose(probs[0, 3], torch.tensor(0.3 + 0.5 / (END + 1)))
    assert torch.allclose(probs[0, END], torch.tensor(0.5 / (END + 1)))
    assert scores.best()[0].item() == 3
    weights.valid[:] = False
    assert torch.allclose(weights.combine(raw).words, raw.words.log_softmax(-1))
    assert torch.allclose(weights.loss(raw, torch.tensor([2])), raw.loss(torch.tensor([2])))


def test_picture_mass_unchanged():
    torch.manual_seed(390)
    raw = Scores(
        torch.randn(2, END + 1),
        torch.tensor([2.0, -0.5]),
        torch.randn(2, 3),
        torch.tensor([[0, 0, 1], [1, 0, 1]]),
    )
    c = Copy(
        torch.randn(2),
        torch.randn(2, 5),
        torch.tensor([[1, 2, 2, 2, 4], [2, 4, 5, 6, 5]]),
        torch.ones(2, 5, dtype=torch.bool),
    )
    full = c.combine(raw)
    for target in [[V + 1, V], [V, 2], [5, END], [2, 5]]:
        y = torch.tensor(target)
        assert torch.allclose(full.loss(y), c.loss(raw, y), atol=1e-6)
    assert torch.equal(raw.loss(torch.tensor([V, V])), full.loss(torch.tensor([V, V])))
    assert torch.allclose(full.words.exp().sum(-1), torch.ones(2))


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("use_copy", [True, False])
def test_rescored_cache_and_loss(mixed, use_copy):
    g, a = sample(use_copy)
    t = g.dic().detach()
    b = [
        Bound(
            (START, PICTURE, *([V] if mixed else []), 1, END, USER, 3, END, ASSISTANT),
            (),
            (0,) if mixed else (),
        ),
        Bound(
            (START, PICTURE, *([V, V + 1] if mixed else []), 1, 11, 1, END, USER, 11, END, ASSISTANT),
            (),
            (1, 2) if mixed else (),
        ),
    ]
    prompts = Prompt.from_bound(b, "cpu", torch.randn(3, 8) if mixed else None)
    assert a.plain.updates is a.art.updates
    assert not any(k.startswith("plain.") for k in a.state_dict())
    a.eval()
    a0 = []
    dec = a.decoder(g, t, prompts)
    acts = dec.generate(prompts, limit=4, observe=lambda step, keys, s, choice, logp: a0.append(logp))
    ids = torch.full((2, max(len(x.prompt) for x in b) + 3), PAD, dtype=torch.long)
    rows = []
    columns = []
    y = []
    j = []
    for n, (row, pred) in enumerate(zip(b, acts)):
        ids[n, : len(row.prompt) + len(pred) - 1] = torch.tensor((*row.prompt, *pred[:-1]))
        for f, k in enumerate(pred):
            rows.append(n)
            columns.append(len(row.prompt) - 1 + f)
            y.append(k)
            j.append(f)
    x = Batch(
        ids,
        prompts.occurrences,
        torch.tensor(rows),
        torch.tensor(columns),
        torch.tensor(y),
        torch.tensor(list(map(len, acts))),
        torch.tensor([0, 1]),
    )
    losses = a.loss(g, t, x, prompts.lengths, torch.tensor(j), max(map(len, acts)))
    vals = torch.stack(a0)
    assert torch.allclose(
        losses, torch.stack([-vals[: len(seq), i].mean() for i, seq in enumerate(acts)]), atol=1e-5
    )
    losses.mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in a.parameters())
    assert not any(p.grad is not None for p in g.parameters())
    if use_copy:
        if (x.target >= V).all():
            # No text factor supervises a pure sequence of picture actions.
            assert a.source.gate.weight.grad.abs().sum() == 0
            x.target[0] = 1
            a.loss(g, t, x, prompts.lengths, torch.tensor(j), max(map(len, acts))).mean().backward()
        assert a.source.gate.weight.grad.abs().sum() > 0
        assert a.source.query.weight.grad.abs().sum() > 0
        h = a.art.states(g, t, ids, x.occ) if mixed else a.plain.states(g, t, ids)
        keys = Session(a, ids, prompts.lengths, mixed).keys(h, x.occ)
        for k, length in enumerate(prompts.lengths.tolist()):
            assert not keys.words.valid[k, length:].any()
            assert (keys.words.ids[k] < END).all()
            assert sum(keys.words.valid[k]) == [2, 4][k]
