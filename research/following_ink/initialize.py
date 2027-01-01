"""Transfer only the causal body and the projections corresponding to the visible alphabet."""

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from equisymbol.following_ink.model import Writer, Shape
from . import study as s
from .study import c

# Old parameter names grouped in the fused layout. No language modeling head.
GROUPS = {
    "start": ["input_layernorm"],
    "center": ["post_attention_layernorm"],
    "query": ["self_attn.q_norm"],
    "key": ["self_attn.k_norm"],
    "qkv.weight": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    "mix.weight": ["self_attn.o_proj"],
    "expand.weight": ["mlp.gate_proj", "mlp.up_proj"],
    "reduce.weight": ["mlp.down_proj"],
}


def describe(model):
    body = model.output.numel() + sum(p.numel() for p in model.layers.parameters())
    lookup = model.embedding.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    previous = body + 151936 * 1024
    return dict(
        original_tied=previous,
        body=body,
        embedding=lookup,
        copy=total - lookup - body,
        trainable=total,
        net_removed=previous - total,
        original_embedding=151936 * 1024,
    )


@torch.no_grad()
def create(table, device="cuda"):
    torch.manual_seed(s.SEED)
    cfg = c.read(s.pretrain("config.json"))
    shape = Shape(len(table["seed"]))
    assert (
        cfg["tie_word_embeddings"]
        and cfg["model_type"] == "qwen3"
        and cfg["hidden_size"] == shape.width
        and cfg["rope_theta"] == shape.theta
        and cfg["rms_norm_eps"] == 1e-6
        and not cfg["attention_bias"]
        and cfg["num_hidden_layers"] == shape.layers
        and cfg["num_key_value_heads"] == shape.kv
        and cfg["num_attention_heads"] == shape.heads
    )
    # Avoid filling 440M parameters with random material that is immediately discarded.
    with torch.device("meta"):
        model = Writer(shape)
    model.to_empty(device=device)
    model.geometry()
    for layer in (model.locate, model.select, model.weight):
        layer.reset_parameters()
    model.class_ink.weight.normal_(std=0.1)
    model.offset.weight.normal_(std=0.1)
    model.weight.bias.fill_(-2.0)
    with safe_open(
        s.pretrain("model.safetensors"), framework="pt", device="cpu"
    ) as source:
        assert len(source.keys()) == 311
        ref = source.get_tensor("model.embed_tokens.weight")
        assert torch.equal(ref, source.get_tensor("lm_head.weight"))
        old = ref.to(device)
        rows = table["seed"]
        lead = torch.tensor([r[0] if r else 0 for r in rows], device=device)
        model.embedding.weight.copy_(old.index_select(0, lead))
        model.embedding.weight[0].zero_()
        subset = [j for j, row in enumerate(rows) if len(row) > 1]
        indices = torch.tensor(subset, device=device)
        # Compute means in fp32, independently of length.
        starts = torch.tensor([len(rows[j]) for j in subset], device=device).cumsum(0)
        ids = torch.tensor([a for j in subset for a in rows[j]], device=device)
        means = torch.nn.functional.embedding_bag(
            ids, old.float(), torch.nn.functional.pad(starts[:-1], (1, 0)), mode="mean"
        )
        model.embedding.weight.index_copy_(0, indices, means)
        for i, block in enumerate(model.layers):
            params = dict(block.named_parameters())
            assert set(params) == set(GROUPS)
            for name, sub in GROUPS.items():
                pieces = [
                    source.get_tensor(f"model.layers.{i}.{x}.weight") for x in sub
                ]
                params[name].copy_(torch.cat(pieces).to(device))
        model.output.copy_(source.get_tensor("model.norm.weight"))
    return model


def restore(table, weights, device="cpu", dtype=torch.float32):
    shape = Shape(len(table["seed"]))
    with torch.device("meta"):
        model = Writer(shape)
    # Saved weights are fp32. Cast only if the same precision is requested at replay.
    state = load_file(str(weights), device=str(device))
    model.load_state_dict(state, strict=True, assign=True)
    model.to(dtype=dtype)
    model.geometry()
    return model.eval()
