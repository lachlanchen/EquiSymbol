import numpy as np
import pytest
import torch
from equisymbol.visual_dialogue import prompt, site_estimator
from research.retained_sheet import teacher


def tiny():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(897)
    cfg = Qwen3VLConfig(
        text_config=dict(
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_size=64,
            head_dim=16,
            intermediate_size=96,
            vocab_size=151936,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
        ),
        vision_config=dict(
            depth=3,
            num_heads=4,
            hidden_size=48,
            out_hidden_size=64,
            intermediate_size=80,
            num_position_embeddings=64,
            deepstack_visual_indexes=[0, 1, 2],
        ),
        attn_implementation="sdpa",
    )
    net = Qwen3VLForConditionalGeneration(cfg).eval().requires_grad_(False)
    view = prompt.Plane(torch.randn(48, 1536), (1, 6, 8))
    ids = (2, 3, 151652) + (prompt.IMAGE_ID,) * 12 + (151653,)
    full = prompt.Prompt(ids + (3, 4, 7, 9, 3, 8), (view,))
    return net, prompt.Prompt(ids, (view,)), full


def test_group_measures():
    torch.manual_seed(42)
    q, k, v = torch.randn(8, 16), torch.randn(2, 47, 16), torch.randn(2, 47, 16)
    v[1, :, :] = 0.25
    order = torch.arange(31) % 3 == 0
    a, s = teacher.laws(q, k, v, 0.25, 4, 31, order)
    b = teacher.separate(q, k, v, 0.25, 4, 31)
    np.testing.assert_allclose(a.numpy(), b, atol=1.0e-7, rtol=1.0e-5)
    drop = a[~order].sum(0)
    assert 0 < s[0] <= drop[0] + 1.0e-6
    assert s[1].item() == pytest.approx(1 - drop[1].item())
    assert s[2] <= drop[0] / (1 - drop[1]) + 1.0e-6
    assert torch.allclose(teacher.complete(a).sum(0), torch.ones(2))
    v.fill_(17)
    u, w = teacher.laws(q, k, v, 0.25, 4, 31, order)
    assert not u[:, 0].any() and not w[0]


def test_real_hooks():
    net, _, target = tiny()
    before = sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) for m in net.modules()
    )

    def grid(page, shape):
        assert page.shape == (12, 64) and shape == (3, 4)
        return dict(response=site_estimator.choose("grid", shape, budget=4))

    record = teacher.teach(net, target, plan=grid, independent=True)
    assert max(record.check["max_mean_error"]) < 1.0e-6
    assert record.measures.shape == (13, 2)
    keep = record.selection["response"].keep
    erased = record.measures[[i for i in range(12) if i not in keep]].sum(0)
    assert record.check["observed"] <= erased[0] / (1 - erased[1]) + 1.0e-6
    assert record.check["retained"] == pytest.approx(1 - erased[1].item())
    assert torch.equal(teacher.teach(net, target).measures, record.measures)

    def fail(*args):
        raise ValueError("invalid")

    with pytest.raises(ValueError, match="invalid"):
        teacher.teach(net, target, plan=fail)
    assert (
        sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in net.modules())
        == before
    )
