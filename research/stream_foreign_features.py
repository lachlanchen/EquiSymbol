"""Compute the common per-glyph inputs once on one card, without response gradients."""

from __future__ import annotations
import sys
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from safetensors.torch import save_file, load_file

from radial.stream_foreign_vision import frames, video_patch, Individual, observe
from radial.stream_visual_slots import processor_plane, VisualSlots, REV
from research.stream_foreign_material import LOCAL, PUBLIC, authenticate, PARTS, DIRECTORY
from research.stream_legend import sha, read, write
from research.train_stream_interleaved import load_reader, ATLAS

RESULT = PUBLIC / "observations.json"
BANK = LOCAL / "observations.safetensors"
BIND = [
    "radial/stream_atlas.py",
    "radial/stream_foreign_vision.py",
    "radial/stream_visual_slots.py",
    "research/stream_foreign_features.py",
    "research/train_stream_interleaved.py",
    "tests/test_stream_foreign_vision.py",
]
LIMIT = 21 * 2**30


def gpu():
    if (
        torch.cuda.device_count() != 1
        or "4090" not in torch.cuda.get_device_name()
        or torch.cuda.mem_get_info()[0] < LIMIT
    ):
        raise ValueError("one free 4090 required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(LIMIT / torch.cuda.get_device_properties(0).total_memory)


@torch.inference_mode()
def compare(slots, images):
    raw = frames(images)
    pixels, thw = processor_plane([Image.fromarray(q.cpu().numpy()) for q in raw])
    discrepancy = float((video_patch(raw).cpu() - pixels).abs().max())
    assert discrepancy < 2e-7
    reference = slots.features(pixels, thw)[0].float()
    kernel = Individual(slots.visual)
    z = kernel(images)
    order = torch.arange(len(images) - 1, -1, -1, device=images.device)
    other = kernel(images[order])[order]
    alignment = F.cosine_similarity(reference, z)
    diff = (z - reference).abs()
    delta = float((other - z).abs().max())
    # Matched control for the earlier failed bf16 check. Use the same weights,
    # inputs, kernel and layout, changing only the point of rounding.
    layout = torch.tensor([[1, 2, 2]], device=z.device)
    phase = slots.visual.rot_pos_emb(layout).reshape(1, 4, 1, -1)
    phase = torch.cat((phase, phase), -1).float()
    legacy = Individual(slots.visual)
    legacy.rotation = (phase.cos(), phase.sin())
    prior = legacy(images)
    previous = F.cosine_similarity(reference, prior)
    print(
        "first 32 visual checks before and after",
        float(previous.min()),
        float(alignment.min()),
        float(diff.max()),
        delta,
        flush=True,
    )
    if alignment.min().item() < 0.999 or delta != 0.0:
        raise RuntimeError(("visual context drift", alignment.min().item(), diff.max().item(), delta))
    return dict(
        count=len(images),
        pixels=discrepancy,
        max_error=float(diff.max()),
        min_cos=float(alignment.min()),
        previous_min_cos=float(previous.min()),
        previous_max_error=float((reference - prior).abs().max()),
        exact_coordinates=int((z == reference).sum()),
        coordinates=z.numel(),
        mean_cos=float(alignment.mean()),
        permutation_drift=delta,
    )


def resources(start):
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    return dict(
        wall_seconds=time.perf_counter() - start,
        cpu_seconds=time.process_time(),
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        name=torch.cuda.get_device_name(),
        cgroup_peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
    )


def signatures():
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    return {k: sha(k) for k in BIND} | dict(implementation=sha(m.__file__))


def restore(pin, device):
    if not pin or sha(RESULT) != pin:
        raise ValueError("wrong observations")
    manifest = read(RESULT)
    authenticate(manifest["training"])
    if (
        manifest["atlas"] != sha(ATLAS)
        or manifest["projection"] != sha(BANK)
        or manifest["bindings"] != signatures()
    ):
        raise ValueError("observation drift")
    return load_file(str(BANK), device=device)["vectors"], manifest


def main(training, atlas):
    start = time.perf_counter()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    pins = signatures()
    data = authenticate(training)
    gpu()
    reader = load_reader(atlas, "cuda")
    slots = VisualSlots.load(device="cuda")
    imgs = np.load(DIRECTORY / "ink.npy", mmap_mode="r", allow_pickle=False)
    which = [np.unique(np.fromfile(LOCAL / (part + ".objects"), "<u4")) for part in PARTS]
    ids = np.concatenate(which)
    if len(np.unique(ids)) != len(ids) or len(ids) != data["drawings"]:
        raise RuntimeError("image list")
    sample = torch.from_numpy(imgs[ids[:32]]).cuda()
    counts = compare(slots, sample)
    torch.cuda.synchronize()
    print("visual check", counts, flush=True)
    elapsed = time.perf_counter()
    vectors = None
    for j in range(0, len(ids), 256):
        index = ids[j : j + 256]
        a = observe(slots.visual, reader, torch.from_numpy(imgs[index]).cuda(), 256)
        if vectors is None:
            vectors = torch.zeros(len(imgs), a.size(1), dtype=torch.float32)
        vectors[torch.from_numpy(index.astype("i8"))] = a.cpu()
        if not j % 8192:
            print(j, len(ids), round(time.perf_counter() - elapsed, 3), flush=True)
    torch.cuda.synchronize()
    spent = time.perf_counter() - elapsed
    assert int(vectors.ne(0).any(1).sum()) == len(ids)
    save_file({"vectors": vectors}, BANK)
    original = load_file(str(BANK))["vectors"]
    if not torch.equal(original, vectors) or pins != signatures():
        raise ValueError("visual archive drift")
    report = dict(
        training=training,
        atlas=atlas,
        manifest=read(ATLAS)["manifest"],
        style=reader.model.style,
        views=reader.views,
        parameters=dict(
            qwen_vision=sum(p.numel() for p in slots.parameters()),
            reader=sum(p.numel() for p in reader.model.parameters()),
        ),
        bindings=pins,
        patch_grid=[1, 2, 2],
        views_per_glyph=1,
        width=vectors.size(1),
        rows=vectors.size(0),
        counts=dict(zip(PARTS, map(len, which), strict=True)),
        equivalence=counts,
        vision_revision=REV,
        projection=sha(BANK),
        extraction_seconds=spent,
        resources=resources(start),
    )
    write(RESULT, report)
    print("observations", sha(RESULT), report["resources"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
