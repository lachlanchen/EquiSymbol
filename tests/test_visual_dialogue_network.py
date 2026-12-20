"""Synthetic Qwen-sized alphabet with a 64-wide randomly initialized trunk."""

from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import pytest

from equisymbol.visual_dialogue import network as n, prompt as p, ink
from research.visual_dialogue import prepare


@pytest.fixture(scope="module")
def proc():
    from research.printed_questions.prepare import processor

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("No local tokenizer")
    return processor()


@pytest.fixture()
def trunk():
    from test_visual_trace import tiny

    return tiny()


def example(proc):
    txt = p.request(
        proc,
        "What does the first sentence mean?",
        page="这首歌叫什么名字？",
        as_picture=False,
    )
    art = p.request(
        proc, "Translate this.", page="雨落下来了。", as_picture=True, damage=12
    )
    plain = p.request(proc, "Say hello.", as_picture=False)
    return [art, plain, txt]


def test_input_role_separation(proc):
    a = p.request(proc, "What is written here?", page="湖", as_picture=True)
    b = p.request(proc, "What is written here?", page="海", as_picture=True)
    assert a.ids == b.ids
    assert not torch.equal(a.planes[0].values, b.planes[0].values)
    assert torch.equal(a.planes[1].values, b.planes[1].values)
    x = p.request(proc, "Word", page=ink.typeset("湖"))
    assert torch.equal(x.planes[0].values, a.planes[0].values)
    for plane in a.planes + b.planes:
        assert torch.equal(plane.values, prepare.unpack(prepare.pack(plane.values)))
    with pytest.raises(ValueError):
        p.request(proc, "<|im_end|>", as_picture=False)
    with pytest.raises(ValueError):
        p.request(proc, b"not printed", as_picture=False)
    assert p.drawable("湖\ufeff水\u200b") == "湖水"


def test_matches_unmodified_pretrained_processing(proc):
    text = "How are you?"
    page = "A glimpse of the Moon."
    q = p.request(proc, text, page=page, as_picture=True)
    images = [ink.snapshot(s) for s in (page, text)]
    user = [dict(type="image"), dict(type="image"), dict(type="text", text=p.DOUBLE)]
    rendered = proc.apply_chat_template(
        [dict(role="user", content=user)], tokenize=False, add_generation_prompt=True
    )
    ordinary = proc(text=[rendered], images=images, return_tensors="pt")
    assert list(q.ids) == ordinary.input_ids[0].tolist()
    assert torch.equal(torch.cat([x.values for x in q.planes]), ordinary.pixel_values)


def test_boundary_and_update_parity(proc, trunk):
    q = example(proc)
    y = [(14, 45, p.END), (7, 18, p.END), (33, p.END)]
    kw, lengths, _ = p.batch(trunk, q, completion=y, device="cpu", pad_to=8)
    z = n.encode(trunk, kw, blocks=1)
    original = n.full(trunk, kw).last_hidden_state
    assert not z.requires_grad
    assert torch.equal(n.complete(trunk, z, kw["position_ids"], blocks=1), original)
    delta = n.Update(trunk, blocks=1, rank=4)
    with delta.apply_to(trunk):
        assert torch.equal(n.full(trunk, kw).last_hidden_state, original)
        with torch.no_grad():
            for d in delta.deltas.values():
                d.expand.normal_(0, 0.02)
        raw = n.full(trunk, kw).last_hidden_state
        assert not torch.equal(raw, original)
        fast = n.complete(trunk, z, kw["position_ids"], blocks=1)
        assert torch.equal(fast, raw)
        probes = torch.randn_like(raw)
        grad = torch.autograd.grad((raw * probes).sum(), tuple(delta.parameters()))
        grad2 = torch.autograd.grad((fast * probes).sum(), tuple(delta.parameters()))
        for a, b in zip(grad, grad2, strict=True):
            assert torch.equal(a, b) and a.abs().sum() > 0
    assert torch.equal(n.full(trunk, kw).last_hidden_state, original)
    assert not any(x.grad is not None for x in trunk.parameters())
    with pytest.raises(ValueError):
        n.encode(trunk, kw, blocks=3)
    assert len(lengths) == len(q)


def test_no_future_leak_or_padding_dependency(proc, trunk):
    q = example(proc)
    y = [(14, 45, p.END), (7, 18, p.END), (33, p.END)]
    kw, lengths, _ = p.batch(trunk, q, completion=y, device="cpu", pad_to=8)
    a = n.full(trunk, kw).last_hidden_state
    ix = torch.arange(3), torch.tensor(lengths) - 1
    target = n.targets(trunk, q)
    torch.testing.assert_close(a[ix], target, atol=2e-5, rtol=1e-5)
    for i, x in enumerate(q):
        single = n.targets(trunk, [x])
        torch.testing.assert_close(single[0], target[i], atol=2e-5, rtol=1e-5)
        kw["input_ids"][i, lengths[i] :] = 137
    b = n.full(trunk, kw).last_hidden_state
    torch.testing.assert_close(a[ix], b[ix], atol=0, rtol=0)


def test_cached_glyph_feedback_equals_full_recompute(proc, trunk):
    q = example(proc)
    delta = n.Update(trunk, blocks=1, rank=4)
    with torch.no_grad():
        for d in delta.deltas.values():
            d.expand.normal_(0, 0.003)
    seen = []
    scores = []

    def before(i, t, s):
        seen.append((i, t, s.boundary))

    def observe(t, z):
        scores.append(z.detach().clone())

    generated = n.generate(
        trunk, q, delta, limit=5, before_feedback=before, inspect=observe
    )
    assert {i for i, t, s in seen} == {0, 1, 2}
    assert len(seen) == sum(len(z.feedback) for z in generated)
    with torch.no_grad(), delta.apply_to(trunk):
        for i, row in enumerate(generated):
            current = q[i]
            for t, code in enumerate(row.feedback):
                standalone = n.projector(trunk, n.targets(trunk, [current]))[0]
                torch.testing.assert_close(
                    scores[t][i], standalone, atol=1.5e-5, rtol=1.0e-5
                )
                current = replace(current, ids=current.ids + (code,))
            assert row.record()["size"] == len(row.displayed.ink)
    assert not delta.in_use


def test_raised_callback_uninstalls_adapter(proc, trunk):
    d = n.Update(trunk, blocks=1, rank=4)

    def fail(i, t, p):
        raise RuntimeError("Stop")

    with pytest.raises(RuntimeError, match="Stop"):
        n.generate(trunk, [example(proc)[0]], d, limit=1, before_feedback=fail)
    assert not d.in_use
    for module in trunk.language_model.layers[-1].modules():
        assert not module._forward_hooks


def test_zeros_and_corrupt_cache():
    gray = torch.from_numpy(np.arange(256).astype(np.uint8))
    assert torch.equal(prepare.pack(prepare.unpack(gray)), gray)
    with pytest.raises(ArithmeticError):
        prepare.pack(torch.tensor([0.0]))
