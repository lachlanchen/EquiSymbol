"""Select the frozen-weight storage and attention implementation for a training round."""
import json
import os
from pathlib import Path

import torch

from radial.vision_chat import VisionChat
from research.chat_assets import checksum

MODES = ("bf16", "deterministic-bf16", "deterministic-packed")


def configure(mode, receipt):
    if mode not in MODES:
        raise ValueError(f"Unknown training storage {mode!r}")
    if mode == "bf16":
        return {}
    record = json.loads(receipt.read_text())
    if not record["qualified"] or not record["deterministic"]:
        raise ValueError("Deterministic storage comparison did not qualify")
    for key, name in (("model","vision_lossless_native"),("codec","vision_lossless"),("cuda","vision_lossless_cuda")):
        if checksum(Path("radial") / (name + ".py")) != record[key]:
            raise ValueError("Frozen-matrix implementation differs from the verified version")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return dict(weight_storage=mode, storage_receipt=checksum(receipt), storage_configuration=checksum(Path(__file__)))


def restore(mode, adapter):
    if mode == "deterministic-packed":
        from radial.vision_lossless_native import load_native
        return load_native("cuda", adapter, verify=True)
    return VisionChat("cuda", adapter)


def logical_parameters(chat):
    count = sum(p.numel() for p in chat.model.parameters())
    if hasattr(chat, "packing"):
        from radial.vision_lossless import ExactLinear
        count += chat.packing["weights"]
        count += sum(m.bias.numel() for m in chat.model.modules() if isinstance(m, ExactLinear) and m.bias is not None)
    return count
