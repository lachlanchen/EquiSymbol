import copy
import pytest
import torch

from radial.stream_dialogue_language import restore_text, Tied


class Weights:
    def __init__(self, language):
        self.tensors = {
            "model.language_model." + k: v.detach().clone() for k, v in language.state_dict().items()
        }
        self.requested = []

    def keys(self):
        return [*self.tensors, "model.visual.never_requested"]

    def get_tensor(self, name):
        assert name.startswith("model.language_model.")
        self.requested.append(name)
        return self.tensors[name]


def test_language_path():
    transformers = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    cfg = transformers.Qwen3VLTextConfig(
        hidden_size=128,
        intermediate_size=160,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=97,
        rope_scaling={"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(41)
    net = transformers.Qwen3VLTextModel(cfg).eval()
    provider = Weights(net)
    other = Tied(restore_text(copy.deepcopy(cfg), provider, "cpu"))
    assert set(provider.requested) == set(provider.tensors)
    assert other.lm_head.weight is other.model.language_model.embed_tokens.weight
    assert sum(p.numel() for p in other.parameters()) == sum(p.numel() for p in net.parameters())
    with torch.no_grad():
        ids = torch.tensor([[13, 42, 0, 17, 81]])
        a = net(input_ids=ids, use_cache=True)
        b = other.model(input_ids=ids, use_cache=True)
        assert torch.equal(a.last_hidden_state, b.last_hidden_state)
        a = net(input_ids=ids[:, -1:], past_key_values=a.past_key_values, use_cache=True)
        b = other.model(input_ids=ids[:, -1:], past_key_values=b.past_key_values, use_cache=True)
        assert torch.equal(a.last_hidden_state, b.last_hidden_state)
        assert torch.equal(
            other.lm_head(b.last_hidden_state), a.last_hidden_state @ net.embed_tokens.weight.T
        )
    with pytest.raises(ValueError, match="physical"):
        other.model(pixel_values=None)
    provider.tensors.popitem()
    with pytest.raises(ValueError, match="Wrong"):
        restore_text(cfg, provider, "cpu")
