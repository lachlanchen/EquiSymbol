"""Read only the pinned language state. The word table stays with the teacher."""

import torch
from equisymbol.ink_span import context as ctx, eye
from safetensors.torch import load_file
from . import alphabet, study as s
from .study import c


def get():
    path = s.assets()
    state = torch.load(
        path / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert state["bert.embeddings.word_embeddings.weight"].shape == (21128, 768)
    return state


def optical(receipt):
    if not receipt["passed"]:
        raise RuntimeError("The synthetic camera check failed")
    net = torch.nn.ModuleDict(dict(eye=eye.Eye(receipt["n"]), regions=eye.Regions()))
    net.load_state_dict(load_file(c.check(s.EYE, receipt["state"])))
    return net.eval().requires_grad_(False)


def context(state, blocks):
    result = ctx.Context(len(blocks))
    with torch.no_grad():

        def copy(dst, src):
            for key, param in dst.named_parameters():
                value = state[f"{src}.{key}"]
                assert value.shape == param.shape
                param.copy_(value)

        for dest, src in (
            (result.pos, "position_embeddings"),
            (result.region, "token_type_embeddings"),
            (result.initial, "LayerNorm"),
        ):
            copy(dest, "bert.embeddings." + src)
        for j, i in enumerate(blocks):
            layer = result.body[j]
            base = f"bert.encoder.layer.{i}."
            for key in ("weight", "bias"):
                qkv = torch.cat(
                    [
                        state[base + f"attention.self.{kind}.{key}"]
                        for kind in ("query", "key", "value")
                    ]
                )
                getattr(layer.qkv, key).copy_(qkv)
            for module, name in (
                (layer.combine, "attention.output.dense"),
                (layer.first, "attention.output.LayerNorm"),
                (layer.hidden, "intermediate.dense"),
                (layer.down, "output.dense"),
                (layer.last, "output.LayerNorm"),
            ):
                copy(module, base + name)
        copy(result.ends, "qa_outputs")
    return result.eval()


def reader(state, meta, full=False):
    dirs, labels = alphabet.direction(
        meta, state["bert.embeddings.word_embeddings.weight"]
    )
    blocks = tuple(range(12)) if full else ctx.KEEP
    # Avoid a second allocation for 78M temporary parameters.
    with torch.device("meta"):
        model = ctx.Reader(meta["n"], len(blocks))
    model.directions, model.marker = dirs.detach(), labels.detach()
    model.reader = context(state, blocks)
    return model.eval()


def footprint(net):
    return {
        key: sum(v.numel() for v in items)
        for key, items in (
            ("parameters", net.parameters()),
            ("buffers", net.buffers()),
            ("saved", net.state_dict().values()),
        )
    }
