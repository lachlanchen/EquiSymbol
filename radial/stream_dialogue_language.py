"""Use the text weights alone when native eyes supply every image position.

One shared, verified archive. No converted copy, visual tower or double
embedding. The ordinary chat path accepts words; illustrated questions go
through the local bank and its trained optical adapter.
"""

from __future__ import annotations
import json
from pathlib import Path

from safetensors import safe_open
from torch import nn
import torch

from .stream_actions import Alphabet, Spellings
from .stream_factor_code import VisualChannel
from .stream_partner import ENTRIES, Partner, STOPS
from .stream_visual_slots import ROOT, verified, file_hash


def restore_text(config, weights, device):
    from transformers.integrations.accelerate import init_empty_weights
    from transformers.modeling_utils import no_init_weights
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    # The rotary frequencies are nonpersistent buffers, absent from the
    # checkpoint. Construct them normally while parameters are on meta.
    config._attn_implementation = "sdpa"
    with no_init_weights(), init_empty_weights(include_buffers=False):
        language = Qwen3VLTextModel(config)
    prefix = "model.language_model."
    required = {prefix + k for k in language.state_dict()}
    found = {k for k in weights.keys() if k.startswith(prefix)}
    if required != found:
        raise ValueError("Wrong text parameter keys")
    tensors = {k[len(prefix) :]: weights.get_tensor(k) for k in sorted(found)}
    language.load_state_dict(tensors, assign=True, strict=True)
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    if any(x.is_meta for x in (*language.parameters(), *language.buffers())):
        raise RuntimeError("Incomplete text model initialization")
    # Cast *parameters* only. Rotary coordinates stay at their original precision.
    language.requires_grad_(False).eval()
    for p in language.parameters():
        if p.dtype != dtype:
            p.data = p.data.to(dtype)
    return language.to(device)


def language_only(root=ROOT, device="cuda"):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    root = Path(root)
    info = verified(root)
    for name in ("generation_config.json", "tokenizer.json"):
        if info[name]["sha256"] != file_hash(root / name):
            raise ValueError("Changed text runtime")
    v = json.loads((root / "generation_config.json").read_bytes())
    config = Qwen3VLTextConfig(**json.loads((root / "config.json").read_bytes())["text_config"])
    if tuple(v["eos_token_id"]) != STOPS or (config.vocab_size, config.hidden_size) != (ENTRIES, 2048):
        raise ValueError("Changed lexical geometry")
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as w:
        return restore_text(config, w, device)


class TextPath(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.language_model = language
        # Maintain the partner's parameter accounting ABI.
        self.visual = nn.ModuleList()

    def forward(self, **kwargs):
        if any(k in kwargs for k in ("pixel_values", "image_grid_thw", "pixel_values_videos")):
            raise ValueError("Pass physical images through the native camera")
        return self.language_model(**kwargs)


class Tied(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.model = TextPath(language)
        with torch.device("meta"):
            self.lm_head = nn.Linear(language.config.hidden_size, language.config.vocab_size, bias=False)
        self.lm_head.weight = language.embed_tokens.weight
        self.requires_grad_(False).eval()


class TextPartner(Partner):
    @classmethod
    def load(cls, tiles, *, root=ROOT, device="cuda", destination=None):
        network = Tied(language_only(root, device))
        channel = VisualChannel(Alphabet.qwen(Spellings(tiles), Path(root)))
        return cls(network, channel, destination=destination, field=False)

    def _inputs(self, q):
        if q.planes:
            raise ValueError("Use the native optical layer for a picture request")
        return super()._inputs(q)

    def to_field(self):
        raise ValueError("Use the mixed decoder for the visual field")
