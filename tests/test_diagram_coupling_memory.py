import pytest
import torch
from equisymbol.visual_dialogue import picture_memory as m, prompt as p


def plane(w):
    return p.Plane(torch.randn(4 * w, 1536), (1, 2, 2 * w))


def request(page, question):
    def sight(x):
        return (151652,) + (p.IMAGE_ID,) * x.length + (151653,)

    suffix = (83, 83, 45, 61) if question is None else sight(question)
    return p.Prompt(
        (13, 46) + sight(page) + suffix + (15, 8),
        (page,) if question is None else (page, question),
    )


def small():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=151936,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rope_scaling=dict(
                rope_type="default", mrope_interleaved=True, mrope_section=[2, 3, 3]
            ),
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=48,
            num_heads=2,
            out_hidden_size=32,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        image_token_id=p.IMAGE_ID,
        video_token_id=151656,
        tie_word_embeddings=False,
    )
    return Qwen3VLForConditionalGeneration(config).requires_grad_(False).eval()


def test_causal_page():
    torch.manual_seed(133)
    model = small()
    paper = plane(5)
    cases = [request(paper, w) for w in (plane(2), None, plane(6), plane(3))]
    expected = torch.cat([m.singleton(model, t).logits for t in cases])
    mem = m.PictureMemory(model, cases[0])
    before = [(k.clone(), v.clone()) for k, v in mem.layers]
    n = mem.size
    assert n == 9
    for ids in [[0], [1], [2, 0, 1, 3], [3, 2, 0], [1, 1]]:
        out = mem.read([cases[i] for i in ids])
        torch.testing.assert_close(out.logits, expected[ids], rtol=1e-5, atol=1e-6)
        assert out.reused == len(ids) * n and mem.bytes > 0
        assert out.visual == sum(
            len(cases[j].planes) > 1 and cases[j].planes[1].length for j in ids
        )
    assert all(
        torch.equal(x, a) and torch.equal(y, b)
        for (x, y), (a, b) in zip(before, mem.layers)
    )
    changed = request(plane(5), None)
    with pytest.raises(ValueError):
        mem.read([changed])
    obj = p.Prompt((99,) + cases[0].ids[1:], cases[0].planes)
    with pytest.raises(ValueError):
        mem.read([obj])
    with pytest.raises(ValueError):
        mem.read([])
