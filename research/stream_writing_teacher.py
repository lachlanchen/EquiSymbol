"""Frozen image similarities from isolated 64 by 64 glyphs. No language weights."""

from __future__ import annotations

import sys
import time
import os
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from PIL import Image
from radial.stream_visual_slots import VisualSlots, REV, processor_plane
from research.stream_writing_faces import LOCAL, PUB
from research.stream_writing_draws import bind, SEED, stamp, inventory, gpu, resources
from research.stream_legend import read, write, sha

VECTOR = LOCAL / "vision.safetensors"
CARD = PUB / "teacher.json"
DIM = 768
CORE = (
    "radial/stream_visual_slots.py",
    "research/stream_writing_teacher.py",
    "research/stream_writing_draws.py",
    "research/stream_runtime.py",
    "research/stream_writing_faces.py",
    "research/stream_writing_inventory.py",
)


def settings():
    from transformers.models.qwen3_vl import modeling_qwen3_vl

    return {k: sha(k) for k in CORE} | dict(runtime=sha(modeling_qwen3_vl.__file__))


def grayscale(data):
    if data.ndim != 3 or data.shape[1:] != (48, 48) or data.dtype != torch.uint8 or not len(data):
        raise ValueError("Expected a batch of original, calibrated glyphs")
    x = F.interpolate(data.float()[:, None], size=(64, 64), mode="bilinear", align_corners=False)
    return 255 - x[:, 0].round().clamp(0, 255).byte()


def packed(photos):
    if photos.dtype != torch.uint8 or photos.ndim != 3 or photos.shape[1:] != (64, 64):
        raise ValueError("bad view")
    p = (photos.float() * (1 / 255.0) - 0.5) * 2.0
    p = p.reshape(-1, 2, 2, 16, 2, 2, 16).permute(0, 1, 4, 2, 5, 3, 6).reshape(-1, 1, 16, 16)
    return p.expand(-1, 6, 16, 16).reshape(-1, 1536).contiguous()


class Vision:
    """One 4 x 4 patch grid per batch element. Never let two images attend to one another."""

    @torch.no_grad()
    def __init__(self, network):
        if network.training or any(v.requires_grad for v in network.parameters()):
            raise ValueError("Freeze camera")
        self.vision = network
        self.like = next(network.parameters())
        grid = torch.tensor([[1, 4, 4]], device=self.like.device)
        self.bias = network.fast_pos_embed_interpolate(grid).reshape(1, 16, -1)
        phase = network.rot_pos_emb(grid).reshape(1, 16, 1, -1)
        both = torch.cat((phase, phase), -1)
        self.cs = both.cos().float(), both.sin().float()
        self.end = network.deepstack_visual_indexes[-1]
        self.k = network.config.out_hidden_size

    def rotate(self, x):
        a, b = x.float().chunk(2, -1)
        c, s = self.cs
        return (x.float() * c + torch.cat((-b, a), -1) * s).to(x.dtype)

    @torch.inference_mode()
    def merged(self, photos):
        n = len(photos)
        z = self.vision.patch_embed(packed(photos).to(self.like)).reshape(n, 16, -1) + self.bias
        for j, block in enumerate(self.vision.blocks):
            m = block.attn
            u = block.norm1(z)
            q, k, v = m.qkv(u).reshape(n, 16, 3, m.num_heads, -1).unbind(2)
            t = F.scaled_dot_product_attention(
                self.rotate(q).transpose(1, 2),
                self.rotate(k).transpose(1, 2),
                v.transpose(1, 2),
                scale=m.scaling,
            )
            z = z + m.proj(t.transpose(1, 2).reshape_as(u))
            z = z + block.mlp(block.norm2(z))
            if j == self.end:
                earlier = (
                    self.vision.deepstack_merger_list[-1](z.flatten(0, 1)).reshape(n, 4, self.k).float()
                )
        later = self.vision.merger(z.flatten(0, 1)).reshape(n, 4, self.k).float()
        return earlier, later

    @torch.inference_mode()
    def __call__(self, images):
        # Both layers have equal weight and unit Euclidean length before centering.
        v = self.merged(grayscale(images))
        return torch.cat([F.normalize(p.mean(1), dim=1) for p in v], 1)


def verify(slots, fast, x):
    photos = grayscale(x)
    p, g = processor_plane([Image.fromarray(z) for z in photos.cpu().numpy()])
    assert torch.equal(p, packed(photos).cpu())
    final, layers = slots.features(p, g)
    official = layers[-1], final
    out = fast.merged(photos)
    restored = fast.merged(photos.flip(0))
    report = {}
    for k, h, r, z in zip(("intermediate", "final"), official, out, restored, strict=True):
        raw = h.float().reshape_as(r)
        c = F.cosine_similarity(raw, r, dim=-1)
        check = F.cosine_similarity(z.flip(0), r, dim=-1)
        report[k] = dict(
            mergers=c.numel(),
            min_cos=c.min().item(),
            mean_cos=c.mean().item(),
            max_difference=(raw - r).abs().max().item(),
            permuted_cos=check.min().item(),
            permuted_max=(z.flip(0) - r).abs().max().item(),
        )
        if not c.min() >= 0.999 or not check.min() >= 0.999:
            raise ValueError(report)
    return report


def normalize(z, mu):
    return F.normalize(z.float() - mu, dim=-1)


def measure(z):
    return dict(
        maximum=float(z.abs().max()), mean_abs=float(z.abs().mean()), rms=float(z.square().mean().sqrt())
    )


def verify_state(pin, inputs):
    if not pin or sha(CARD) != pin:
        raise ValueError("teacher pin")
    manifest = read(CARD)
    assert manifest["inputs"] == inputs and manifest["sha256"] == sha(VECTOR)
    assert all(manifest["programs"][p] == sha(p) for p in CORE)
    return manifest


@torch.inference_mode()
def generate(data, recount):
    clock = time.perf_counter()
    if CARD.exists() or VECTOR.exists():
        raise FileExistsError("already generated")
    info = bind(data, recount)
    with gpu() as (run, cg):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        pins = settings()
        sheets, y, _, _ = inventory(data)
        n = len(sheets)
        key = stamp(sheets)
        slots = VisualSlots.load(device=run.device, dtype=torch.bfloat16)
        fast = Vision(slots.visual)
        raw = torch.from_numpy(sheets).to(run.device)
        del sheets
        trial = verify(slots, fast, raw[:32])
        print(n, trial, flush=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        features = torch.empty((n, 2 * fast.k), device=run.device, dtype=torch.float16)
        first = fast(raw[:512])
        for j, batch in enumerate(raw.split(384)):
            out = fast(batch)
            features[j * 384 : j * 384 + len(batch)] = out
            if j % 64 == 0:
                print("teacher", j * 384, n, round(time.perf_counter() - t, 3), flush=True)
        mu = features.mean(0, dtype=torch.float32)
        torch.cuda.synchronize()
        extract = time.perf_counter() - t
        gen = torch.Generator(device="cpu").manual_seed(SEED + 10)
        projection = torch.randn(features.shape[1], DIM, generator=gen).to(run.device)
        vectors = torch.empty((n, DIM), dtype=torch.float16, device=run.device)
        for j, chunk in enumerate(features.split(4096)):
            z = normalize(chunk, mu)
            vectors[j * 4096 : j * 4096 + len(z)] = F.normalize(z @ projection, dim=1)
        z = normalize(first, mu)
        w = F.normalize(vectors[:512].float(), dim=1)
        distortion = measure((z @ z.T - w @ w.T)[~torch.eye(512, dtype=torch.bool, device=run.device)])
        assert torch.isfinite(vectors).all()
        norms = vectors.norm(dim=1, dtype=torch.float32)
        assert 0.999 <= float(norms.min()) and float(norms.max()) <= 1.001
        local = vectors.cpu()
        tmp = VECTOR.with_suffix(".tmp")
        fields = dict(vectors=local, projection=projection.cpu(), center=mu.cpu())
        save_file(fields, str(tmp))
        check = load_file(str(tmp))
        assert fields.keys() == check.keys() and all(torch.equal(v, check[k]) for k, v in fields.items())
        digest = sha(tmp)
        if pins != settings() or bind(data, recount) != info:
            raise ValueError("changed features")
        os.replace(tmp, VECTOR)
        assert sha(VECTOR) == digest
        write(
            CARD,
            dict(
                inputs=info,
                programs=pins,
                revision=REV,
                tiles=key,
                labels=stamp(y),
                teacher="visual only",
                parameters=sum(p.numel() for p in slots.parameters()),
                layers=[fast.end, len(slots.visual.blocks) - 1],
                samples=n,
                source_width=features.size(1),
                target_width=DIM,
                checks=trial,
                extraction=extract,
                distortion=distortion,
                bytes=VECTOR.stat().st_size,
                sha256=sha(VECTOR),
                cost=resources(run, cg, clock),
            ),
        )
        print("validated", sha(CARD), distortion)


if __name__ == "__main__":
    generate(*sys.argv[1:])
