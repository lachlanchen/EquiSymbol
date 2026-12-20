"""Restore the unadapted shared trunk without a private detector or training corpus."""

import os
import torch
from .. import setup_reader
from . import session


def load(device, eye):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root = setup_reader.base.ROOT
    if not root.is_dir():
        raise FileNotFoundError(
            "Run python -m equisymbol.setup_reader --download or --folder PATH first"
        )
    setup_reader.verify(root)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    generator = Qwen3VLForConditionalGeneration.from_pretrained(
        root,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    generator.requires_grad_(False).eval().to(device)
    trunk = generator.model
    if (
        generator.lm_head.weight.data_ptr()
        != trunk.language_model.embed_tokens.weight.data_ptr()
    ):
        raise ValueError("Expected the tied input and output weights")
    owner = session.Model(processor, trunk, None, name="untouched")
    data = setup_reader.release()
    n = sum(p.numel() for p in trunk.parameters())
    optical = sum(p.numel() for p in eye.model.parameters())
    owner.about = dict(
        model="untouched",
        edition="public",
        source=data["repo"],
        revision=data["revision"],
        base=next(
            f["sha256"] for f in data["files"] if f["file"] == "model.safetensors"
        ),
        detector="line reader on CPU",
        adapter=None,
        pointer=None,
        components={"backbone": n, "line_reader": optical, "adapter": 0},
        parameters=n + optical,
        device=str(device),
    )
    return owner
