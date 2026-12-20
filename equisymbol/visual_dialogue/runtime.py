"""One verified backbone for writing and, where fitted, returning source regions."""

from __future__ import annotations
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from radial import stream_visual_slots as release
from . import session, network, layout

ROOT = release.HOME
MODELS = ROOT / ".local/stream-v1/visual-dialogue"
RELEASE = ROOT / "evidence/stream-v1/visual-dialogue"
ARMS = ("untouched", "answers", "predict")


def sha(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def check_files(arm):
    if arm not in ARMS:
        raise ValueError("Select untouched, answers or predict")
    if arm == "untouched":
        return None, None
    which = RELEASE / (arm + ".json")
    file = MODELS / (arm + ".safetensors")
    if not which.is_file() or not file.is_file():
        raise FileNotFoundError(
            "The requested visual writer has no local trained release"
        )
    ledger = json.loads(which.read_bytes())
    if not (
        ledger["arm"] == arm
        and ledger["parameters"] == 6225920
        and ledger["initial"] != ledger["terminal"]
        and ledger["gpu"]["revision"] == release.REV
        and ledger["order"]["steps"] == 2048
        and ledger["weight_bytes"] == file.stat().st_size
        and ledger["weights"] == sha(file)
    ):
        raise ValueError("Unexpected visual writer")
    return file, ledger


def load(arm, *, device="cpu", pointer=None, expected=None):
    """Production checkpoint only. No training text, passages or answers required."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    d = torch.device(device)
    file, ledger = check_files(arm)
    if expected and (not ledger or expected != ledger["weights"]):
        raise ValueError("The requested update does not match its external digest")
    locator = None
    if pointer:
        from equisymbol import located_load

        locator = located_load.load(pointer, device=d)
        proc, trunk, sensor = locator.proc, locator.vision.trunk, locator.detector
        files = release.verified()
    else:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        files = release.verified()
        for k, fields in files.items():
            if (
                k
                not in ("config.json", "model.safetensors", "preprocessor_config.json")
                and sha(release.ROOT / k) != fields["sha256"]
            ):
                raise ValueError("Different visual processor")
        sensor = layout.detector(d, ROOT / layout.WEIGHT)
        proc = AutoProcessor.from_pretrained(release.ROOT, local_files_only=True)
        generator = Qwen3VLForConditionalGeneration.from_pretrained(
            release.ROOT,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        generator.requires_grad_(False).eval().to(d)
        trunk = generator.model
        if (
            generator.lm_head.weight.data_ptr()
            != trunk.language_model.embed_tokens.weight.data_ptr()
        ):
            raise ValueError("This model needs the original tied table")
    base = files["model.safetensors"]["sha256"]
    delta = None
    if file:
        if base != ledger["gpu"]["base"]["sha256"]:
            raise ValueError("Incompatible visual-language weights")
        delta = network.Update(trunk)
        state = load_file(file)
        if any(
            t.dtype != torch.float32 or not torch.isfinite(t).all()
            for t in state.values()
        ):
            raise ValueError("Invalid learned matrices")
        delta.load_state_dict(state, strict=True)
        delta.eval().requires_grad_(False).to(d)
    model = session.Model(proc, trunk, sensor, delta=delta, name=arm, locator=locator)

    def count(net):
        return sum(p.numel() for p in net.parameters()) if net is not None else 0

    costs = {
        "backbone": count(trunk),
        "adapter": count(delta),
        "page_detector": count(sensor),
    }
    if locator:
        costs.update(
            pointer=count(locator.heads["visual"]),
            word_camera=count(locator.camera),
            camera_reference=locator.directions.numel(),
        )
    model.about = dict(
        model=arm,
        source="Qwen/Qwen3-VL-2B-Instruct",
        revision=release.REV,
        base=base,
        detector=layout.CHECKSUM,
        adapter=ledger["weights"] if ledger else None,
        components=costs,
        parameters=sum(costs.values()),
        pointer=pointer,
        device=str(d),
    )
    return model


@contextmanager
def machine(name):
    """Single process. GPU acquisition is exclusive with the local trainers."""
    torch.set_num_threads(1)
    if name == "cpu":
        yield "cpu"
        return
    if name not in ("0", "1"):
        raise ValueError("Choose a local device")
    if torch.cuda.is_initialized():
        raise RuntimeError("GPU access must be acquired before opening a model")
    from research.stream_runtime import job

    os.environ["CUDA_VISIBLE_DEVICES"] = name
    try:
        with job(0.78) as run:
            yield run.device
    except BlockingIOError as exc:
        raise RuntimeError(
            "That GPU is already in use. No additional copy has been loaded."
        ) from exc
