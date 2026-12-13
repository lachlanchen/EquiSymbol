"""Shared, label-free observation of only the pixels retained by the training screen."""

from __future__ import annotations
import sys
import time
import numpy as np
from safetensors.torch import save_file, load_file
import torch
from radial.stream_dialogue_camera import Camera
from radial.stream_visual_match import InkStem, CHANNELS
from radial.stream_routed_writer import PRIOR, STEM
from research import stream_foreign_features as base
from research.stream_dialogue_data import MEM, OUT, authenticated, h, read, write, sha

ATLAS = "bb543deb878b06df631b4eb3868e8d652798df6c27d87e803b6bb82e2b4a2352"
SOURCE = OUT / "observations.json"
BANK = MEM.parent / "observations.safetensors"
BIND = [
    "radial/stream_dialogue_camera.py",
    "radial/stream_visual_match.py",
    "radial/stream_brush.py",
    "research/stream_dialogue_features.py",
    "research/stream_dialogue_data.py",
    "radial/stream_routed_writer.py",
]


def bindings():
    return base.signatures() | {k: sha(k) for k in BIND}


def sensors(device):
    return base.load_reader(ATLAS, device), InkStem.load(PRIOR / "brush.safetensors", STEM, device)


def restore(pin, *, small=False, device="cuda"):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Observation receipt required")
    info = read(SOURCE)
    if info["bindings"] != bindings() or sha(BANK) != info["features"]:
        raise ValueError("Changed sensors")
    meta = authenticated(info["training"])
    xs = load_file(str(BANK), device="cpu")
    if len(xs["native"]) != meta["distinct_ink"] or xs["native"].shape[1] != CHANNELS:
        raise ValueError("Changed observation set")
    return (xs["native"] if small else torch.cat((xs["vision"], xs["native"]), 1)).to(device), info


def count(model):
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Surprise trainable")
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def main(pin):
    start = time.perf_counter()
    if SOURCE.exists() or BANK.exists():
        raise FileExistsError(BANK)
    meta = authenticated(pin)
    pins = bindings()
    base.gpu()
    large = base.VisualSlots.load(device="cuda")
    a, b = sensors("cuda")
    model = Camera(a, b, large.visual)
    compact = Camera(a, b)
    images = np.load(MEM / "ink.npy", mmap_mode="r", allow_pickle=False)
    assert images.shape == (meta["distinct_ink"], 48, 48)
    check = torch.from_numpy(images[np.linspace(0, len(images) - 1, 32, dtype=int)]).cuda()
    control = base.compare(large, check)
    v = model(check)
    assert torch.equal(v[:, -CHANNELS:], compact(check))
    assert torch.equal(v[:, : 2048 + 512], base.observe(large.visual, a, check))
    assert torch.isfinite(v).all()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    vectors = torch.empty((len(images), 2048 + CHANNELS), device="cpu")
    for j in range(0, len(images), 256):
        x = torch.from_numpy(images[j : j + 256].copy()).cuda()
        vectors[j : j + 256] = model(x).cpu()
        if not j % 8192:
            print("read", j, len(images), round(time.perf_counter() - begin, 2), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    blank = int((vectors[:, -CHANNELS:] == 0).all(-1).sum())
    blocks = dict(vision=vectors[:, :2048].contiguous(), native=vectors[:, -CHANNELS:].contiguous())
    assert bindings() == pins
    save_file(blocks, BANK)
    restored = load_file(str(BANK), device="cpu")
    assert all(torch.equal(restored[k], v) for k, v in blocks.items())
    counts = dict(vision=count(large), atlas=count(a.model), stem=count(b))
    result = dict(
        training=pin,
        atlas=ATLAS,
        stem=STEM,
        bindings=pins,
        features=sha(BANK),
        native_hash=h(blocks["native"].numpy().tobytes()),
        rows=len(vectors),
        blank=blank,
        shape={k: list(v.shape) for k, v in blocks.items()},
        parameters=counts,
        comparison=dict(original=control, native_equal=32, shared_equal=32),
        extraction=elapsed,
        cost=base.resources(start),
    )
    write(SOURCE, result)
    print(sha(SOURCE), counts, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
