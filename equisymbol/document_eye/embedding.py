"""Optional offline document comparison with a local 2B encoder.

Only a PIL image or an explicit text query enters the model. Never pass an
untrusted URL to an image loader, use a dynamically imported model file or
interpret the query as a conversation.
"""

from __future__ import annotations

from math import floor, ceil, sqrt
from time import perf_counter

import numpy as np
from PIL import Image

PAGE = "Represent the user's input."
QUERY = (
    "Find the document page that answers this question or contains the requested entry."
)
WIDTH = 2048
UNIT = 32


def canvas(size):
    """Nearest legal image grid, shrinking large scans and enlarging tiny queries."""
    w, h = size
    if min(w, h) <= 0 or max(w, h) / min(w, h) > 200:
        raise ValueError("Expected a positive image with bounded aspect ratio")
    x, y = (max(1, round(d / UNIT)) for d in (w, h))
    if x * y > 1800:
        k = sqrt(1800 / (w * h))
        x, y = (max(1, floor(d * k)) for d in (w, h))
    elif x * y < 4:
        k = sqrt(4 / (w * h))
        x, y = (max(1, ceil(d * k)) for d in (w, h))
    return x * UNIT, y * UNIT


def format_input(media, *, query):
    if isinstance(media, Image.Image):
        w, h = canvas(media.size)
        picture = media.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
        content = dict(type="image", image=picture)
    elif query and isinstance(media, str) and media.strip() and "<|" not in media:
        picture = None
        content = dict(type="text", text=media)
    else:
        raise ValueError("Use a printed page or a plain question")
    chat = [
        dict(role="system", content=[dict(type="text", text=QUERY if query else PAGE)]),
        dict(role="user", content=[content]),
    ]
    return chat, picture


class Encoder:
    """Load tensor weights through the installed transformers implementation only."""

    def __init__(self, root, *, device="cuda:0"):
        import torch
        from transformers import Qwen3VLModel, Qwen3VLProcessor

        self.device = torch.device(device)
        self.processor = Qwen3VLProcessor.from_pretrained(
            root, padding_side="right", local_files_only=True
        )
        model, info = Qwen3VLModel.from_pretrained(
            root,
            local_files_only=True,
            use_safetensors=True,
            # This embedding checkpoint is the bare model under the
            # conditional-generation container's "model." prefix.
            key_mapping={r"^model\.": ""},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Incomplete document encoder {str(info)[:480]}")
        self.model = model.eval().requires_grad_(False).to(self.device)
        if self.model.config.text_config.hidden_size != WIDTH or not all(
            p.device == self.device for p in model.parameters()
        ):
            raise ValueError("Wrong model configuration")
        self.parameters = sum(p.numel() for p in model.parameters())

    def encode(self, media, *, query=False):
        import torch

        tic = perf_counter()
        chat, image = format_input(media, query=query)
        prompt = self.processor.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        incoming = self.processor(
            text=[prompt],
            images=[image] if image is not None else None,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        )
        patches = int((incoming.input_ids == self.model.config.image_token_id).sum())
        if image is not None:
            w, h = image.size
            if patches != (w // UNIT) * (h // UNIT) or not patches:
                raise ValueError("Input image was dropped")
        elif patches:
            raise ValueError("Unexpected image positions")
        length = incoming.input_ids.shape[-1]
        if length > 8192 or not incoming.attention_mask.bool().all():
            raise ValueError("Unexpected padding or overlong input")
        with torch.inference_mode():
            args = {k: v.to(self.device) for k, v in incoming.items()}
            first = perf_counter()
            outputs = self.model(**args, use_cache=False)
            state = outputs.last_hidden_state[0, -1].float()
            vec = torch.nn.functional.normalize(state, dim=-1).cpu().numpy()
            end = perf_counter()
        if vec.shape != (WIDTH,) or not abs(float(np.linalg.norm(vec)) - 1) < 2e-5:
            raise ValueError("Invalid document embedding")
        return vec, dict(
            seconds=end - tic,
            compute=end - first,
            positions=length,
            patches=patches,
            shape=list(image.size) if image is not None else None,
        )
