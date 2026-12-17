"""Bound inputs and resources for transfer from paragraph pictures to whole scans."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
import torch
from research.stream_legend import sha
from research.stream_foreign_features import resources
from research.glyph_law.inputs import bounds

PUBLIC = Path("evidence/stream-v1/one-field")
PRIVATE = Path(".local/stream-v1/one-field")
PLAN = PUBLIC / "protocol.md"
RULE = "6b3929daeb972d0966356ce2b0d5475e54f25fc18d16da2efafdedfba804240e"
SEED = 603171
ORDER = ("direct", "next", "aligned")
CODE = (
    "equisymbol/one_field.py",
    "research/one_field/common.py",
    "equisymbol/scan_reader.py",
    "equisymbol/scan_pixels.py",
    "equisymbol/context_reader.py",
    "equisymbol/grouped_reading.py",
    "radial/stream_visual_quotation.py",
    "radial/stream_image_pointer.py",
    "radial/stream_visual_encoder.py",
)


def bind(rule, *files):
    if not __debug__ or rule != RULE or sha(PLAN) != rule:
        raise ValueError("Check the research design")
    return dict(plan=rule, code={name: sha(name) for name in (*CODE, *files)})


def cpu_cost(cg, t):
    x = dict(
        seconds=perf_counter() - t,
        peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )
    if x["seconds"] > 5400 or x["peak"] > 8 << 30 or x["swap"]:
        raise RuntimeError("CPU allowance exceeded")
    return x


def device_cost(t, limit=3600):
    torch.cuda.synchronize()
    x = resources(t)
    if (
        x["wall_seconds"] > limit
        or x["allocated"] > 19 << 30
        or x["swap"]
        or "4090" not in x["name"]
        or x["cgroup_peak"] > 20 << 30
    ):
        raise RuntimeError("Device allowance exceeded", x)
    return x


def setup(outputs, *, cpu):
    t = perf_counter()
    cg = bounds(8 if cpu else 20, not cpu)
    if any(k.exists() for k in outputs):
        raise FileExistsError("Preserve the original result")
    for k in outputs:
        k.parent.mkdir(parents=True, exist_ok=True)
    return cg, t
