"""Project only the original heritage training rasters through the visual partner."""

from __future__ import annotations
import sys
import os
import time
import torch
import numpy as np
from PIL import Image
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from radial.stream_foreign_vision import Individual, frames, video_patch
from radial.stream_visual_slots import VisualSlots, REV, processor_plane
from research import stream_oracle_fit as work
from research.stream_legend import sha, read

BIND = [
    "research/observe_stream_oracle.py",
    "evidence/stream-v1/heritage/oracle/eyes/observation-precision.json",
    "radial/stream_visual_slots.py",
    "radial/stream_foreign_vision.py",
    "radial/stream_atlas.py",
    "evidence/multimodal/assets.json",
]


@torch.inference_mode()
def validate(slots, extract, ink, results):
    idx = torch.linspace(0, len(ink) - 1, 32, device=ink.device).round().long()
    sample = ink[idx]
    selected = results[idx].float()
    independent = []
    patch_error = 0.0
    for raster in sample:
        cell = frames(raster[None])
        values, layout = processor_plane([Image.fromarray(cell[0].cpu().numpy())])
        patch_error = max(patch_error, (video_patch(cell).cpu() - values).abs().max().item())
        independent.append(slots.features(values, layout)[0].float())
    independent = torch.cat(independent)
    other = extract(sample.flip(0)).flip(0)
    a = F.cosine_similarity(selected, independent)
    b = F.cosine_similarity(selected, other)
    check = dict(
        originals=len(idx),
        worst_cosine=float(a.min()),
        max_difference=float((selected - independent).abs().max()),
        patch_error=patch_error,
        reversed_cosine=float(b.min()),
        reversed_difference=float((selected - other).abs().max()),
    )
    if patch_error >= 2e-7 or min(float(a.min()), float(b.min())) < 0.999:
        raise ValueError(check)
    return check


@torch.inference_mode()
def run(owner):
    from transformers.models.qwen3_vl import modeling_qwen3_vl

    start = time.perf_counter()
    cg = work.setup()
    out = work.CACHE
    if out.exists() or work.VISION.exists():
        raise FileExistsError("training view already extracted")
    pins = work.pins(BIND)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    ref = work.base.data
    source = ref.TARGET / "fit.u8"
    with np.load(ref.LOCAL / "full.npz") as data:
        assert np.array_equal(data["rows"], np.arange(249524))
    raw = np.fromfile(source, np.uint8).reshape(249524, 48, 48)
    ink = torch.from_numpy(raw).to(owner.device)
    torch.set_float32_matmul_precision("highest")
    slots = VisualSlots.load(device=owner.device, dtype=torch.float32)
    extract = Individual(slots.visual)
    items = list(slots.visual.parameters())
    assert all(not t.requires_grad for t in items)
    storage = torch.empty((len(ink), 2048), device=owner.device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    ready = time.perf_counter()
    for i in range(0, len(ink), 512):
        storage[i : i + 512].copy_(extract(ink[i : i + 512]))
        if i % 32768 == 0:
            torch.cuda.synchronize()
            print("observed", min(i + 512, len(ink)), time.perf_counter() - ready, flush=True)
    torch.cuda.synchronize()
    wall = time.perf_counter() - ready
    checked = validate(slots, extract, ink, storage)
    if not torch.isfinite(storage).all():
        raise ValueError("nonfinite vision")
    tmp = out.with_suffix(".part")
    save_file({"features": storage.cpu()}, tmp)
    if not torch.equal(storage.cpu(), load_file(tmp)["features"]):
        raise ValueError("training cache roundtrip")
    os.replace(tmp, out)
    work.publish(
        work.VISION,
        dict(
            design=work.DESIGN,
            bindings=pins,
            source=sha(source),
            training=work.base.INPUT,
            revision=REV,
            visual_source=sha(modeling_qwen3_vl.__file__),
            shape=list(storage.shape),
            dtype=str(storage.dtype),
            encoder_dtype=str(next(slots.visual.parameters()).dtype),
            matmul_precision=torch.get_float32_matmul_precision(),
            visual_parameters=sum(p.numel() for p in items),
            visual_weight_bytes=sum(p.numel() * p.element_size() for p in items),
            cache=sha(out),
            bytes=out.stat().st_size,
            checks=checked,
            setup=ready - start,
            seconds_observe=wall,
            seconds_total=time.perf_counter() - start,
            **work.measures(owner, cg),
        ),
    )


def table(pin, device):
    if not pin or sha(work.VISION) != pin:
        raise ValueError("unverified relation source")
    r = read(work.VISION)
    if (
        r["design"] != work.DESIGN
        or r["training"] != work.base.INPUT
        or r["revision"] != REV
        or r["cache"] != sha(work.CACHE)
    ):
        raise ValueError("partner views differ")
    if r["bindings"] != work.pins(BIND):
        raise ValueError("code changed")
    x = load_file(work.CACHE, device="cpu")["features"].to(device)
    if x.dtype != torch.bfloat16 or x.shape != (249524, 2048):
        raise ValueError("bad visual features")
    mean = x.mean(0, dtype=torch.float32)
    z = torch.empty_like(x, dtype=torch.float16)
    for i in range(0, len(x), 4096):
        z[i : i + 4096] = F.normalize(x[i : i + 4096].float() - mean)
    if not torch.isfinite(z).all() or z.norm(dim=1).amin() < 0.999:
        raise ArithmeticError("invalid unit direction")
    return z


if __name__ == "__main__":
    if sys.argv[1:] != [work.DESIGN]:
        raise SystemExit("pass the signed design digest")
    with work.single() as owner:
        run(owner)
