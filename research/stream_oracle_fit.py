"""Train-only access to inherited signs. No publisher manifests or evaluation images."""

from __future__ import annotations
import os
import time
import torch
from research import train_stream_open_sign as base
from research.stream_legend import sha
from research.stream_runtime import job

PLAN = base.data.PRIOR / "oracle/eyes/plan.md"
PUBLIC = PLAN.parent
LOCAL = base.data.TARGET / "oracle/eyes"
DESIGN = "0c8bf84ac871f9f58e5fe60712797ec1285bbf1002661867513d1b2b5ca76de6"
ORIGINAL = "856b560e543394dc23cb3cbf858afe120fde4cedbe78ec3ba44b749cea6d00fb"
TAGS = ("native-1", "guided-1", "native-2", "guided-2")
CACHE = LOCAL / "training.safetensors"
VISION = PUBLIC / "observations.json"
INPUTS = [
    "research/stream_oracle_fit.py",
    "research/stream_open_sign_data.py",
    "research/stream_heritage.py",
    "research/stream_legend.py",
    "research/train_stream_open_sign.py",
    "research/train_stream_sign.py",
    "research/stream_runtime.py",
    "radial/stream_open_sign.py",
    "radial/glyph_sign.py",
    "radial/glyph_line.py",
]


def files(tag):
    if tag not in TAGS:
        raise ValueError(tag)
    if tag == "native-1":
        f, w, _ = base.paths("all")
    else:
        f, w = PUBLIC / (tag + ".json"), LOCAL / (tag + ".safetensors")
    return f, w, w.with_suffix(".table.npy")


def pins(add):
    if not __debug__ or sha(PLAN) != DESIGN:
        raise ValueError("new protocol")
    owner_verified = base.reviewed("all", ORIGINAL)
    control, weights, table = files("native-1")
    assert owner_verified["head"] == sha(table)
    report = base.data.verify(base.INPUT)
    assert report["counts"]["settings"]["full"] == dict(
        earlier=249524, printed=93438, labels=13331, earlier_classes=12480, printed_classes=10135
    )
    return {str(k): sha(k) for k in [*INPUTS, *add, PLAN, control, base.data.REPORT]}


def setup():
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name():
        raise RuntimeError("one 4090")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    os.umask(0o077)
    LOCAL.mkdir(parents=True, exist_ok=True)
    return base.admit()


def measures(owner, cg):
    torch.cuda.synchronize()
    x = dict(
        gpu=owner.usage(),
        peak_bytes=int((cg / "memory.peak").read_text()),
        host_swap=int((cg / "memory.swap.peak").read_text()),
        cpu_seconds=time.process_time(),
    )
    if x["host_swap"] or x["gpu"][0]["peak"] >= 14 * 2**30:
        raise ValueError("budget")
    return x


def publish(f, info):
    from research.stream_legend import write

    if f.exists():
        raise FileExistsError(f)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    write(f, info)
    f.chmod(0o644)
    print("released", f, sha(f), flush=True)


def single():
    return job(fraction=0.56)
