"""Cut, patch orientation, question independence and feature accounting."""

from types import SimpleNamespace
import pytest
import torch
from PIL import Image, ImageDraw
from equisymbol import visual_trace as tr


def test_grid_orientation():
    points = tr.spatial_grid(
        [[0, 0, 10, 10], [20, 0, 30, 10], [0, 10, 10, 20], [14, 9, 16, 11]],
        (20, 30),
        "cpu",
    )
    # Pixel means are exactly linear near the vertical boundary only at the centre.
    pooled = tr.pool(torch.tensor([[[0.0, 1, 2, 3, 4, 5]]]), points, (2, 3)).flatten()
    assert pooled[0] < pooled[1] < pooled[2]
    assert pooled[3].item() == pytest.approx(2.5)
    assert not tr.pool(
        torch.ones(1, 1, 6), tr.spatial_grid([], (20, 30), "cpu"), (2, 3)
    ).numel()


def test_physical_question_picture():
    z = tr.picture(tr.typeset("Whose office is marked 12.5%?"))
    assert max(z.size) <= 1024 and min(z.size) >= 64
    assert z.getextrema()[0] == (0, 255)
    with pytest.raises(ValueError):
        tr.typeset(" ")
    with pytest.raises(ValueError):
        tr.typeset("X" * 4097)


def test_conditional_maps():
    generator = torch.Generator().manual_seed(3132)
    q = torch.randn(2, 3, 4, 9, 16, generator=generator)
    cache = SimpleNamespace(
        layers=[
            SimpleNamespace(keys=torch.randn(1, 2, 9, 16, generator=generator))
            for _ in range(3)
        ]
    )
    grid = tr.spatial_grid([[9, 9, 11, 11], [49, 29, 51, 31]], (40, 60), "cpu")
    res = tr.attention_field(q, cache, 1, 6, torch.tensor([7, 9]), grid, (2, 3))
    # Slow head-by-head reference for every coordinate, including multi-query heads.
    base = []
    for n, t in enumerate((7, 9)):
        channels = []
        for layer, obj in enumerate(cache.layers):
            for head in range(4):
                k = obj.keys[0, head // 2, 1:7]
                p = (q[n, layer, head, :t] @ k.T / 4).softmax(-1)
                for a in (p[-1], p[-6:-1].mean(0), p[:-6].amax(0)):
                    channels.append(tr.pool(a[None, None], grid, (2, 3)))
        base.append(torch.cat(channels, -1))
    expected = (tr.SCALE * torch.log1p(6 * torch.cat(base))).round().byte()
    assert torch.equal(res, expected)


def tiny():
    from transformers import Qwen3VLConfig, Qwen3VLModel

    text = dict(
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_scaling=dict(
            rope_type="default", mrope_interleaved=True, mrope_section=[2, 3, 3]
        ),
    )
    vision = dict(
        hidden_size=64,
        out_hidden_size=64,
        depth=3,
        num_heads=4,
        intermediate_size=128,
        num_position_embeddings=64,
        patch_size=16,
        spatial_merge_size=2,
        deepstack_visual_indexes=[1],
    )
    config = Qwen3VLConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=151655,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(33)
    return Qwen3VLModel(config).eval().requires_grad_(False)


def test_split_full_and_independent_questions():
    from pathlib import Path

    if not Path(".local/multimodal/base/tokenizer.json").exists():
        pytest.skip("local tokenizer absent")
    from research.printed_questions.prepare import processor

    proc = processor()
    model = tiny()
    v = tr.Vision(model)
    im = Image.new("RGB", (256, 352), "white")
    ImageDraw.Draw(im).rectangle((26, 37, 155, 195), fill="blue")
    pg = tr.prepare_page(proc, im)
    f = v.encode(pg, [[13, 5, 45, 29], [120, 19, 180, 200]], (im.height, im.width))
    assert f.words.shape == (2, 64)
    with pytest.raises(ValueError):
        tr.prepare_question(proc, "x<|im_end|>")
    qs = [
        "Who?",
        tr.typeset("Who?"),
        tr.typeset("When was the first printing?"),
        "When was the first printing?",
    ]
    parts = [tr.prepare_question(proc, s) for s in qs]
    for q, a in zip(qs, parts):
        contents = [
            dict(type="image"),
            dict(type="text", text=tr.TYPED + q if isinstance(q, str) else tr.PICTURED),
        ]
        imgs = [im]
        if isinstance(q, bytes):
            imgs.append(tr.picture(q))
            contents.append(dict(type="image"))
        prompt = proc.apply_chat_template(
            [dict(role="user", content=contents)],
            tokenize=False,
            add_generation_prompt=True,
        )
        actual = proc(text=[prompt], images=imgs, return_tensors="pt")
        assert torch.equal(actual.input_ids, torch.cat((pg.ids, a.ids), dim=1))
        assert torch.equal(actual.pixel_values, tr._join([pg, a])[0])
    saved = [layer.keys.clone() for layer in f.cache.layers]
    batch = v.query(f, parts)
    reverse = v.query(f, parts[::-1])
    assert batch.attention.shape == (4, 2, 3 * 4 * 3)
    assert torch.equal(batch.attention, reverse.attention.flip(0))
    assert torch.equal(batch.summary, reverse.summary.flip(0))
    assert not torch.equal(batch.summary[0], batch.summary[1])
    for i, part in enumerate(parts):
        single = v.query(f, [part])
        full = v.combined(f, part)
        assert torch.equal(full.attention, single.attention)
        assert torch.equal(full.summary, single.summary)
        assert torch.equal(batch.attention[i], full.attention[0])
        assert torch.equal(batch.summary[i], full.summary[0])
    for x, y in zip(f.cache.layers, saved, strict=True):
        assert torch.equal(x.keys, y)
    assert not model.language_model.rotary_emb._forward_hooks
    assert all(
        not layer.self_attn.q_norm._forward_hooks
        for layer in model.language_model.layers
    )
