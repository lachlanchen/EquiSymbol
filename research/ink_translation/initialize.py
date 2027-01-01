"""Use the original six blocks on each side, remapping both lookup tables."""

import torch
from equisymbol.ink_translation.model import Writer, Pages
from . import study as s

OLD = 65001
W = 512


def weights():
    state = torch.load(
        s.teacher("pytorch_model.bin"), map_location="cpu", weights_only=True
    )
    assert len(state) == 258 and sum(x.numel() for x in state.values()) == 144569321
    for side in ("encoder", "decoder"):
        assert torch.equal(
            state["model.shared.weight"], state[f"model.{side}.embed_tokens.weight"]
        )
    return state


def lookup(bank, spec):
    index = torch.tensor(spec, dtype=torch.long)
    active = index >= 0
    out = bank[index.clamp_min(0)]
    if not active.all():
        # Unknown glyphs receive centered random initial conditions. Distinct
        # rows already before the first update, no alias of the unknown token.
        generator = torch.Generator().manual_seed(s.SEED + 15)
        train = out[active]
        noise = torch.randn(((~active).sum().item(), bank.size(1)), generator=generator)
        out[~active] = noise * train.std(0, unbiased=False) + train.mean(0)
    return out


def page(side, archive, layer, addresses):
    src = {
        k.removeprefix("model." + side + "."): v
        for k, v in archive.items()
        if k.startswith("model." + side + ".")
    }
    dst = dict(position=src.pop("embed_positions.weight"))
    src_bank = src.pop("embed_tokens.weight")
    dst["embed.weight"] = lookup(src_bank, addresses) if addresses else src_bank
    for i in range(len(layer.layers)):
        name = f"layers.{i}."

        def transfer(target, *labels):
            for k in ["weight", "bias"]:
                values = [src.pop(name + x + "." + k) for x in labels]
                dst[name + target + "." + k] = (
                    torch.cat(values, dim=0) if len(values) > 1 else values[0]
                )

        transfer("qkv", *(f"self_attn.{k}_proj" for k in ("q", "k", "v")))
        transfer("after", "self_attn_layer_norm")
        transfer("combine", "self_attn.out_proj")
        if side == "decoder":
            transfer("to_query", "encoder_attn.q_proj")
            transfer("to_kv", "encoder_attn.k_proj", "encoder_attn.v_proj")
            transfer("out", "encoder_attn.out_proj")
            transfer("middle", "encoder_attn_layer_norm")
        transfer("expand", "fc1")
        transfer("reduce", "fc2")
        transfer("final", "final_layer_norm")
    if src:
        raise ValueError(f"Unmapped {side} parameters: {set(src)}")
    layer.load_state_dict(dst, strict=True)


@torch.no_grad()
def restore(description, *, original=False, anchor=False, state=None):
    archive = weights() if state is None else state
    if anchor and original:
        raise ValueError("Choose a whole original or a source anchor")
    source = None if original else description["source"]
    target = None if original else description["target"]
    if anchor:
        net = Pages(len(source))
        page("encoder", archive, net, source)
        return net.eval().requires_grad_(False)
    net = Writer(
        OLD if original else len(source),
        OLD if original else len(target),
        legacy=original,
    )
    page("encoder", archive, net.encoder, source)
    page("decoder", archive, net.decoder, target)
    logits = archive["final_logits_bias"].reshape(-1)
    if original:
        net.bias.copy_(logits)
    else:
        index = torch.tensor(target, dtype=torch.long)
        net.bias.copy_(torch.where(index < 0, 0.0, logits[index]))
    return net
