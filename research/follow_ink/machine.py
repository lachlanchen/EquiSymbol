"""One exclusive device for public-data training and measurement."""

from __future__ import annotations
from contextlib import contextmanager
import ctypes as ct
from importlib.metadata import version
from time import perf_counter, time

from equisymbol import setup_reader
from research.stream_runtime import job
import torch

from .study import R, M, c, bindings

FILES = (
    R / "machine.py",
    R / "learning.py",
    R / "project.py",
    M / "lookback.py",
    M / "prompt.py",
    M / "network.py",
    M / "surface.py",
    "equisymbol/setup_reader.py",
    "equisymbol/visible_reply.py",
    "research/stream_runtime.py",
    "research/vision_paths.py",
    "radial/stream_visible_law.py",
    "radial/stream_tape.py",
    "radial/stream_actions.py",
    "radial/stream_raster.py",
    "radial/stream_visual_slots.py",
    "models/glyph-stream/bytes.json",
    "models/glyph-stream/tiles/manifest.json",
    "models/glyph-stream/tiles/palette.bin",
    *(c.R / path for path in ("blocks.py", "learn.py", "common.py")),
)


def bound(*args):
    return bindings(*FILES, *args)


def now():
    torch.cuda.synchronize()
    return perf_counter()


def sample(idx):
    """NVML cumulative physical board counter. The active GPU may have other clients."""
    policy = {"time_s": time(), "index": idx}
    try:
        lib = ct.CDLL("libnvidia-ml.so.1")

        def check(code):
            if code:
                raise OSError("NVML status " + str(code))

        check(lib.nvmlInit_v2())
        try:
            gpu = ct.c_void_p()
            uid = ct.create_string_buffer(96)
            total = ct.c_ulonglong()
            check(lib.nvmlDeviceGetHandleByIndex_v2(ct.c_uint(idx), ct.byref(gpu)))
            check(lib.nvmlDeviceGetUUID(gpu, uid, len(uid)))
            check(lib.nvmlDeviceGetTotalEnergyConsumption(gpu, ct.byref(total)))
            policy.update(uuid=uid.value.decode(), millijoules=total.value)
        finally:
            lib.nvmlShutdown()
    except (AttributeError, OSError) as exc:
        policy["missing"] = str(exc)
    return policy


def consumed(a, b):
    if (
        a.get("uuid")
        and a.get("uuid") == b.get("uuid")
        and b["millijoules"] >= a["millijoules"]
    ):
        return (b["millijoules"] - a["millijoules"]) * 0.001
    return None


@contextmanager
def restore(ledger):
    from transformers import Qwen3VLForConditionalGeneration

    with job(0.78) as run:
        if len(run.gpus) != 1:
            raise ValueError("Use one card")
        initial = sample(run.gpus[0])
        start = now()
        folder = setup_reader.base.ROOT
        setup_reader.verify(folder)
        checked = now()
        model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                folder,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .requires_grad_(False)
            .eval()
            .to(run.device)
        )
        trunk = model.model
        n = sum(p.numel() for p in trunk.parameters())
        if (
            model.lm_head.weight.data_ptr()
            != trunk.language_model.embed_tokens.weight.data_ptr()
            or n != 2127532032
            or trunk.config.text_config.hidden_size != 2048
            or trunk.dtype != torch.bfloat16
        ):
            raise ValueError("Requires the published tied backbone")
        loaded = now()
        ledger.update(
            device=torch.cuda.get_device_name(),
            revision=setup_reader.base.REV,
            parameters=n,
            verify_s=checked - start,
            load_s=loaded - checked,
            versions={
                k: version(k)
                for k in ("torch", "numpy", "transformers", "safetensors", "Pillow")
            },
        )
        yield trunk
        elapsed = now() - loaded
        final = sample(run.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("Above the allocation limit")
        ledger.update(
            operation_s=elapsed,
            initial=initial,
            final=final,
            allocated_peak=peak,
            reserved_peak=torch.cuda.max_memory_reserved(),
            whole_board_j=consumed(initial, final),
        )
