"""Independent value recombination for actual architecture implementations."""

from types import SimpleNamespace
import torch
import pytest

from research.measure_stream_pointer import probe
from radial.stream_language import StreamLM, LanguageConfig


@pytest.mark.parametrize("arm", ["native", "partner"])
@torch.inference_mode()
def test_recombination(arm):
    abc = SimpleNamespace(words=tuple(bytes([i]) for i in range(256)), encode=lambda s: list(s.encode()))
    torch.manual_seed(123)
    if arm == "native":
        net = StreamLM(LanguageConfig(width=32, heads=4, kv=2, hidden=64, depth=3))
    else:
        pytest.importorskip("transformers.models.qwen3_vl")
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

        config = Qwen3VLTextConfig(
            num_hidden_layers=2,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
        )
        net = Qwen3VLTextModel(config)
    check = probe(arm, net.eval(), abc, ("what?", "一二三 four"))
    assert check["relative_l2"] < 1e-5
    assert check["heads"] == 4 * len(net.layers)
    assert all(not x._forward_hooks and not x._forward_pre_hooks for x in net.modules())
