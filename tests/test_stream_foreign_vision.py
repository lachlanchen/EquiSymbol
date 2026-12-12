import pytest
import torch
from PIL import Image

from radial.stream_foreign_vision import frames, video_patch, Individual
from radial.stream_visual_slots import processor_plane


def examples():
    a = torch.arange(3 * 48 * 48, dtype=torch.int).reshape(3, 48, 48)
    return ((a + a.square() // 991) % 256).to(torch.uint8)


def test_qwen_visual_wire():
    pictures = frames(examples())
    raw, grid = processor_plane([Image.fromarray(q.numpy()) for q in pictures])
    assert len(grid) == 3 and torch.allclose(video_patch(pictures), raw, atol=2e-7, rtol=0.0)
    with pytest.raises(ValueError):
        frames(pictures)
    with pytest.raises(ValueError):
        video_patch(examples())


def test_context_free_attention():
    pytest.importorskip("transformers.models.qwen3_vl")
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    cfg = Qwen3VLVisionConfig(
        depth=3,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=4,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(102)
    visual = Qwen3VLVisionModel(cfg).eval()
    with torch.inference_mode():
        pictures = examples()
        raw, grid = processor_plane([Image.fromarray(q.numpy()) for q in frames(pictures)])
        y, _ = visual(hidden_states=raw, grid_thw=grid)
        vectorize = Individual(visual)
        out = vectorize(pictures)
        torch.testing.assert_close(out, y, rtol=2e-5, atol=2e-6)
        order = torch.tensor([2, 2, 0])
        torch.testing.assert_close(vectorize(pictures[order]), out[order], rtol=2e-5, atol=2e-6)
        assert not torch.equal(out[2], out[0])
