"""Compare the same causal retrieval law with and without the extra visual channel."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from radial.stream_atlas import features as describe
from radial.stream_visual_match import Compatibility, InkStem, OLD, CHANNELS, features
from research import emit_stream_practice as first
from research.export_stream_writing_camera import recover
from research.prepare_stream_pair_training import (
    BANK,
    DRAWS,
    STEPS,
    BS,
    WIDTH,
    SEED,
    PUB,
    LOCAL,
    verified,
    sha,
    read,
    write,
)
from research.stream_writing_draws import gpu, resources

FIT = PUB / "fit.json"
STEM = LOCAL / "brush.safetensors"
DECLARATIONS = (
    "radial/stream_visual_match.py",
    "research/train_stream_visual_match.py",
    "research/export_stream_writing_camera.py",
    "research/emit_stream_practice.py",
    "research/train_stream_interleaved.py",
    "research/stream_writing_draws.py",
    "radial/stream_brush.py",
    "radial/stream_atlas.py",
    "radial/stream_affinity.py",
    "radial/stream_mix_decode.py",
    "radial/stream_interleaved.py",
    "research/prepare_stream_pair_training.py",
)
MODELS = {"calibrated": False, "joint": True}


def weights(name):
    if name not in MODELS:
        raise KeyError(name)
    return LOCAL / (name + ".safetensors")


def count(model):
    return sum(p.numel() for p in model.parameters())


def extract(profiles):
    x = recover(profiles)
    name = "refit" if "refit" in x["profiles"] else x["selected"]
    path = Path(x["profiles"][name]["file"]).parent / "encoder.safetensors"
    state = load_file(path)
    assert "names" in state
    shape = {k: v for k, v in state.items() if k not in ("names", "atoms")}
    net = InkStem()
    net.load_state_dict(shape, strict=True)
    save_file(shape, STEM)
    digest = sha(STEM)
    reference = InkStem.load(STEM, digest)
    assert all(torch.equal(v, reference.state_dict()[k]) for k, v in shape.items())
    return dict(
        profile=name, original=sha(path), digest=digest, parameters=count(net), bytes=STEM.stat().st_size
    )


@torch.inference_mode()
def bank(a, b, planes, device):
    left = describe(a, planes[:, 0], 4, cap=256)
    right = torch.cat([b(s.to(device)) for s in planes[:, 1].split(512)])
    assert left.shape == (len(planes), OLD)
    left.masked_fill_(~planes[:, 0].flatten(1).any(1, keepdim=True).bool().to(device), 0.0)
    return torch.cat((left, right), dim=1)


@torch.no_grad()
def covariates(views, draws):
    """Compute query and key coordinates once. Only comparisons get gradients."""
    chunks = []
    for slab in draws.flatten(0, 1).split(4096):
        q = slab[:, :1]
        k = slab[:, 1:-1]
        x = features(views[q], views[k.clamp_min(0)], (q == k)[:, None], True)
        chunks.append(x)
    return torch.cat(chunks, 0).view(*draws.shape[:2], WIDTH, 12)


def logits(layer, samples, masks):
    return F.pad(layer(samples).squeeze(-1).masked_fill(~masks, -torch.inf), (0, 1))


def fit_arm(extra, init, samples, draws):
    t = time.perf_counter()
    device = draws.device
    net = Compatibility(extra)
    net.load_state_dict(init)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    avg = torch.zeros(3, device=device)
    snapshots = []
    for k in range(STEPS):
        step = k + 1
        factor = (
            step / 256
            if step <= 256
            else 0.525 + 0.475 * math.cos(math.pi * (step - 256) / (STEPS - 256))
        )
        opt.param_groups[0]["lr"] = 0.003 * factor
        x = samples[k]
        if not extra:
            x = F.pad(x[:, :, :6], (0, 6))
        y = draws[k, :, -1]
        p = logits(net.layers, x, draws[k, :, 1:-1] >= 0)
        loss = F.cross_entropy(p, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        avg += torch.stack((loss.detach(), (p.detach().argmax(1) == y).float().mean(), norm))
        if step % 512 == 0:
            nll, fraction, grad = (avg / 512).tolist()
            if not all(map(math.isfinite, (nll, fraction, grad))):
                raise ArithmeticError("Invalid training output")
            snapshots.append(dict(step=step, nats=nll, accuracy=fraction, gradient=grad))
            print(
                extra,
                step,
                round(nll, 5),
                round(fraction, 4),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
            avg.zero_()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    name = "joint" if extra else "calibrated"
    path = weights(name)
    save_file(net.state_dict(), path)
    restored = Compatibility.load(path, sha(path), extra, device)
    with torch.no_grad():
        for k in [0, STEPS // 2, STEPS - 1]:
            x = samples[k]
            if not extra:
                x = F.pad(x[:, :, :6], (0, 6))
            torch.testing.assert_close(restored.layers(x), net.layers(x), rtol=0, atol=0)
    return dict(
        updates=step,
        parameters=count(net),
        bytes=path.stat().st_size,
        sha256=sha(path),
        history=snapshots,
        seconds=time.perf_counter() - t,
    )


def attest(pin):
    if not __debug__ or not pin or sha(FIT) != pin:
        raise ValueError("Need original fit digest")
    r = read(FIT)
    assert r["programs"] == {k: sha(k) for k in DECLARATIONS}
    assert sha(STEM) == r["stem"]["digest"] and r["atlas"] == first.STROKE
    assert r["seed"] == SEED and r["material"]
    for k in MODELS:
        assert r["models"][k]["sha256"] == sha(weights(k)) and r["models"][k]["updates"] == STEPS
    return r


def main(inputs, profiles):
    assert (
        __debug__
        and not FIT.exists()
        and not STEM.exists()
        and not any(weights(k).exists() for k in MODELS)
    )
    start = time.perf_counter()
    with gpu() as (run, root):
        doc = verified(inputs)
        software = {p: sha(p) for p in DECLARATIONS}
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        alphabet = extract(profiles)
        device = torch.device("cuda")
        a = first.encoder({}, "original", device)
        b = InkStem.load(STEM, alphabet["digest"], device)
        frames = np.memmap(BANK, dtype="u1", mode="c", shape=(doc["drawings"], 2, 48, 48))
        vectors = bank(a, b, torch.from_numpy(frames), device).clone()
        assert vectors.shape == (len(frames), CHANNELS) and torch.isfinite(vectors).all()
        assert vectors[:, :OLD].ne(0).any(1).all() and vectors[:, OLD:].ne(0).any(1).all()
        indices = torch.from_numpy(np.load(DRAWS, allow_pickle=False)).to(device, dtype=torch.long)
        assert indices.shape == (STEPS, BS, WIDTH + 2)
        table = covariates(vectors, indices)
        assert torch.isfinite(table).all()
        torch.manual_seed(SEED)
        init = Compatibility(False).state_dict()
        models = {}
        for k, extra in MODELS.items():
            probe = Compatibility(extra).to(device)
            probe.load_state_dict(init)
            q = indices[0, :, :1]
            key = indices[0, :, 1:-1]
            ref = probe(vectors[q], vectors[key.clamp_min(0)], (q == key)[:, None]).squeeze(1)
            train_x = table[0] if extra else F.pad(table[0, :, :, :6], (0, 6))
            torch.testing.assert_close(ref, probe.layers(train_x).squeeze(-1))
            models[k] = fit_arm(extra, init, table, indices)
        assert software == {p: sha(p) for p in DECLARATIONS} and time.perf_counter() - start < 5400
        write(
            FIT,
            dict(
                seed=SEED,
                material=inputs,
                programs=software,
                profiles=profiles,
                atlas=first.STROKE,
                atlas_parameters=count(a),
                stem=alphabet,
                models=models,
                resources=resources(run, root, start),
            ),
        )
        attest(sha(FIT))
        print(sha(FIT))


if __name__ == "__main__":
    main(*sys.argv[1:])
