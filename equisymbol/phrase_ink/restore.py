"""Load the pinned three-part language body into the new alphabet on one device."""

from contextlib import ExitStack
from hashlib import sha256
import json
from safetensors import safe_open
import torch
from torch.nn import functional as F
from . import alphabet as a, model

WEIGHTS = {
    "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
}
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


def check(path, digest):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError("Invalid release asset " + path.name)
    return path


@torch.no_grad()
def assign(model, abc, device, embedding):
    original = embedding.to(device)
    leads = torch.tensor([r[0] for r in abc.seeds], device=device)
    into = model.embedding.weight
    into.copy_(original.index_select(0, leads))
    take = [i for i, r in enumerate(abc.seeds) if len(r) > 1]
    where = torch.tensor(take, device=device)
    flat = torch.tensor([k for j in take for k in abc.seeds[j]], device=device)
    spans = torch.tensor([len(abc.seeds[j]) for j in take], device=device).cumsum(0)
    projected = F.embedding_bag(
        flat, original.float(), F.pad(spans[:-1], (1, 0)), mode="mean"
    )
    into.index_copy_(0, where, projected.to(into.dtype))
    # Independently rebuild all rows from their constituents.
    same = torch.tensor(
        [i for i, r in enumerate(abc.seeds) if len(r) == 1], device=device
    )
    if not torch.equal(
        into.index_select(0, same), original.index_select(0, leads[same])
    ):
        raise ValueError("An inherited row has changed")
    expected = torch.stack([original[list(abc.seeds[j])].float().mean(0) for j in take])
    if not torch.equal(expected.to(into.dtype), into.index_select(0, where)):
        raise ValueError("A compositional row has changed")


@torch.no_grad()
def restore(abc, seed=30270306, device="cuda", root=a.DIRECTORY):
    torch.manual_seed(seed)
    cfg = json.loads(check(root / "config.json", a.CONFIG).read_bytes())
    manifest = json.loads(
        check(root / "model.safetensors.index.json", a.INDEX).read_bytes()
    )
    names = manifest["weight_map"]
    shape = model.dimensions(abc)
    if not (
        cfg["model_type"] == "qwen3"
        and cfg["tie_word_embeddings"]
        and cfg["rms_norm_eps"] == 1e-6
        and cfg["rope_theta"] == shape.theta
        and not cfg["attention_bias"]
        and cfg["hidden_size"] == shape.width
        and cfg["num_hidden_layers"] == shape.layers
        and cfg["head_dim"] == shape.head
        and cfg["num_attention_heads"] == shape.heads
        and cfg["num_key_value_heads"] == shape.kv
        and cfg["intermediate_size"] == shape.hidden
        and set(names.values()) == set(WEIGHTS)
    ):
        raise ValueError("Incompatible Qwen configuration")
    with torch.device("meta"):
        net = model.Reader(shape)
    # Leave learned master matrices in fp32, keep the fixed base at its supplied precision.
    for p in net.parameters():
        if not p.requires_grad:
            p.data = p.data.to(dtype=torch.bfloat16)
    net.to_empty(device=device)
    net.geometry()
    net.reset_delta()
    loaded = set()
    physical = 0
    with ExitStack() as stack:
        files = {
            n: stack.enter_context(
                safe_open(check(root / n, h), framework="pt", device="cpu")
            )
            for n, h in WEIGHTS.items()
        }

        def get(k):
            nonlocal physical
            if k in loaded:
                raise ValueError("Repeated base address")
            loaded.add(k)
            row = files[names[k]].get_tensor(k)
            if row.dtype != torch.bfloat16:
                raise ValueError("Expected bfloat16 parameters")
            physical += row.numel() * row.element_size()
            return row

        assign(net, abc, device, get("model.embed_tokens.weight"))
        for i, block in enumerate(net.layers):
            params = {
                k.replace("qkv.main.", "qkv."): v
                for k, v in block.named_parameters()
                if not v.requires_grad
            }
            if set(params) != set(GROUPS):
                raise ValueError("Missing projection")
            for key, group in GROUPS.items():
                # Directly copy into each slice of a fused parameter. No second model copy.
                tgt = params[key]
                pos = 0
                for name in group:
                    source = get(f"model.layers.{i}.{name}.weight")
                    tgt[pos : pos + len(source)].copy_(source)
                    pos += len(source)
                if pos != len(tgt):
                    raise ValueError("Unassigned rows")
        net.output.copy_(get("model.norm.weight"))
    # The pin's index reports 655,360 extra bytes. Use the actual tensor
    # shapes in the authenticated shards, and verify the metadata separately.
    if (
        loaded != names.keys()
        or physical != 8044936192
        or net.count()["base"] * 2 != physical
        or manifest["metadata"]["total_size"] - physical != 655360
    ):
        raise ValueError("Unassigned checkpoint weights")
    return net.eval()
