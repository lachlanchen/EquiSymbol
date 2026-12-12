from types import SimpleNamespace
import pytest
import torch
from radial.stream_foreign import Reader, Probabilities
from radial.stream_foreign_decode import Decoder, Request
from radial.stream_local_words import Bound
from radial.stream_foreign_words import FIRST
from radial.stream_partner import CLOSE, OPEN, CONTENT


def test_parameter_bound_and_balanced_identity():
    cfg = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        attention_dropout=0.0,
    )
    a = Reader(cfg, 2048 + 512)
    b = Reader(cfg, 2048 + 512, handles=True)
    assert b.learned < a.learned <= 2500000
    assert not a.labels.requires_grad
    assert a.labels.sum(-1).eq(0).all()
    assert torch.equal(a.labels @ a.labels.T, 2048 * torch.eye(128))
    z = torch.zeros(2, 3, 2560)
    hidden = a.embed(z)
    assert not torch.equal(hidden[0, 0], hidden[0, 1])
    assert torch.equal(a.embed(z, noid=True)[1, 2], a.sign)


def test_branch_alias_law():
    raw = torch.tensor([[0.5, 0.5]]).log()
    slot = torch.tensor([[0.25, 0.30, 0.45]]).log()
    bank = torch.tensor([[0, 0, 1]])
    high = Probabilities(raw, torch.tensor([0.7]).logit(), slot, bank)
    assert int(high.best()[0]) == FIRST
    assert high.best()[1].exp().item() == pytest.approx(0.7 * 0.55)
    assert [
        high.loss(torch.tensor([k])).neg().exp().item() for k in [0, 1, FIRST, FIRST + 1]
    ] == pytest.approx([0.15, 0.15, 0.385, 0.315])
    tie = Probabilities(raw, torch.zeros(1), torch.zeros((1, 2)), torch.arange(2).view(1, 2))
    assert int(tie.best()[0]) == 0


@pytest.fixture(scope="module")
def language():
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


def examples(handles=False):
    torch.manual_seed(116)
    vectors = torch.randn(4, 288)
    vectors[:, :256] = torch.nn.functional.normalize(vectors[:, :256], dim=-1)
    return [
        Bound((OPEN, 51, FIRST, FIRST + 1, FIRST, 212, 42), (4, 1 if handles else FIRST, CLOSE), (3, 0)),
        Bound((OPEN, FIRST, 45), (1 if handles else FIRST, 21, CLOSE), (1,)),
    ], vectors


def test_plain_hf_parity(language):
    ids = torch.tensor([[OPEN, 2, 3, 4, 5], [54, 30, 20, 40, 7]])
    control = language(input_ids=ids, use_cache=False).last_hidden_state
    a = Reader(language.config, 288).eval()
    got = a.states(language, ids, disabled=True)
    torch.testing.assert_close(got, control, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("handles", [False, True])
def test_actual_frozen_gradients(language, handles):
    records, bank = examples(handles)
    a = Reader(language.config, 288, handles=handles)
    r = Request.batch(records, bank, "cpu", supervised=True)
    vals, losses, (choices, logs) = r.loss(language, a, details=True, use_field=True)
    assert torch.isfinite(vals).all() and torch.isfinite(logs).all()
    assert len(losses) == 6 and choices.ne(OPEN).all()
    vals.mean().backward()
    assert all(x.grad is None for x in language.parameters())
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in a.parameters())
    assert a.project[0].weight.grad.norm() > 0 and a.updates[0].v[1].weight.grad.norm() > 0
    assert a.transfers["1"][1].weight.grad.norm() > 0
    with pytest.raises(ValueError):
        Decoder(language, a.eval()).generate(r, 2)


def test_field_prompt_causality_and_image_feedback(language):
    records, bank = examples()
    a = Reader(language.config, 288).eval()
    with torch.no_grad():
        for k, p in a.named_parameters():
            if "1.weight" in k and p.abs().sum() == 0:
                p.normal_(std=0.003)
    r = Request.batch(records, bank, "cpu")
    st = a.states(language, r.ids, r.local)
    second = bank.clone()
    second[0] *= -1
    change = Request.batch(records, second, "cpu")
    other = a.states(language, change.ids, change.local)
    torch.testing.assert_close(st[:, :3], other[:, :3])
    assert not torch.allclose(st[0, 4], other[0, 4])
    pairs = a.keys(st, r.local)
    state = st[torch.arange(2), r.length - 1]
    z = a.score(language, state, pairs)
    y = a.score(language, state, a.keys(st, r.local, use_field=False))
    torch.testing.assert_close(z.slots, y.slots, atol=1e-5, rtol=1e-5)
    assert z.logits[:, OPEN].isneginf().all()
    altered = a.score(language, state, pairs, edit=lambda f: f + 4 * pairs.basis[1])
    torch.testing.assert_close(
        altered.slots[0] - z.slots[0], torch.tensor([0.0, 4.0, 0.0]), atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(z.logits, altered.logits)
    cache = {}
    a.states(language, r.ids, r.local, cache=cache)
    append = torch.tensor([[FIRST + 1], [FIRST]])
    visible = torch.arange(8)[None, :] < r.length[:, None]
    visible[:, 7] = True
    actual = a.states(
        language, append, r.local, steps=r.length, cache=cache, visible=visible[:, None, None, :]
    )
    for i, b in enumerate(records):
        with_word = Bound(b.prompt + (int(append[i, 0]),), (), b.objects)
        p = Request.batch([with_word], bank, "cpu")
        # Only previous source occurrences participate in image transfer.
        local = Request.batch([b], bank, "cpu").local
        expected = a.states(language, p.ids, local)
        torch.testing.assert_close(actual[i, 0], expected[0, -1], rtol=2e-5, atol=3e-6)
    d = Decoder(language, a)
    output = d.generate(r, 3)
    assert output == [d.generate(Request.batch([item], bank, "cpu"), 3)[0] for item in records]
    assert output == d.generate(r, 3, field=False)
    with pytest.raises(ValueError):
        d.generate(r, 3, wire=lambda t, k, e: k + 1)


def test_missing_records_invalid_ordinal():
    _, bank = examples()
    with pytest.raises(ValueError):
        Request.batch([Bound((OPEN, 11, 12, FIRST + 1), (), (1,))], bank, "cpu")
    with pytest.raises(ValueError):
        Request.batch([Bound((OPEN, 22, FIRST), (CONTENT,), (1,))], bank, "cpu", supervised=True)
