"""Restore the visual reader against the training operator's external checksum."""

from __future__ import annotations
import json
import os
from hashlib import sha256
from pathlib import Path
from safetensors.torch import load_file
import torch

from . import ink_pointer, located, visual_features, visual_trace

DEFAULT = Path("evidence/stream-v1/visual-localization/models.json")
SOURCE = Path(".local/multimodal/base")


def sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate(path, checksum, arms):
    if not checksum or sha(path) != checksum:
        raise ValueError("Supply the published model digest")
    meta = json.loads(Path(path).read_bytes())
    if (
        not arms
        or len(arms) != len(set(arms))
        or any(x not in ink_pointer.ARMS for x in arms)
    ):
        raise ValueError("Expected named reading conditions")
    if meta["format"] != "visual-selector/1" or meta["torch"] != torch.__version__:
        raise ValueError("Reader implementation changed")
    for name, value in meta["code"].items():
        if sha(name) != value:
            raise ValueError("Changed inference code " + name)
    from transformers.models.qwen3_vl import modeling_qwen3_vl as implementation

    if sha(implementation.__file__) != meta["implementation"]:
        raise ValueError("Transformer version")
    for name, value in meta["backbone"].items():
        if Path(name).name != name or sha(SOURCE / name) != value:
            raise ValueError("Incomplete backbone")
    for key in (*arms, "locate", "read", "directions"):
        src = meta["assets"][key]
        if sha(src["path"]) != src["sha256"]:
            raise ValueError("Changed model " + key)
    return meta


def load(checksum, *, arms=("visual",), path=DEFAULT, device="cuda:0"):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    meta = validate(path, checksum, arms)
    device = torch.device(device)
    entries = meta["assets"]

    def state(key):
        return load_file(entries[key]["path"], device="cpu")

    def component(net, key):
        net.load_state_dict(state(key), strict=True)
        if sum(z.numel() for z in net.parameters()) != entries[key]["parameters"]:
            raise ValueError("Model architecture changed")
        return net.eval().requires_grad_(False).to(device)

    detector = component(located.sv.Detector(), "locate")
    camera = component(visual_features.Camera(), "read")
    directions = state("directions")["ink"].to(device)
    if directions.shape != (94, 256) or not torch.isfinite(directions).all().item():
        raise ValueError("Invalid camera basis")
    heads = {name: component(ink_pointer.Pointer(name), name) for name in arms}
    processor = AutoProcessor.from_pretrained(SOURCE, local_files_only=True)
    assistant = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            SOURCE,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    reader = located.Reader(
        processor,
        visual_trace.Vision(assistant.model),
        detector,
        camera,
        directions,
        heads,
    )
    if any(reader.inventory(arm) != meta["parameters"][arm] for arm in arms):
        raise ValueError("Reader parameter count changed")
    return reader
