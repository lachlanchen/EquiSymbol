"""Matched, isolated retrieval on a preloaded visual page. No transcript inputs."""

from __future__ import annotations

from hashlib import sha256
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

BATCH = 256
REPS = 5
SAMPLES = 2048


def raw(image):
    v = image.flatten(1).float()
    return F.normalize(v - v.mean(1, keepdim=True), dim=1)


def qwen_layer(extractor, inputs):
    # Match the shared mask exactly up to the size required by the optical transformer.
    scaled = F.interpolate(inputs[:, None].float(), size=(64, 64), mode="bilinear", align_corners=False)
    gray = 255 - scaled[:, 0].round().clamp_(0.0, 255.0).byte()
    stage = extractor.merged(gray)
    return torch.cat([F.normalize(k.float().mean(1), dim=1) for k in stage], dim=1)


def validate_qwen(slots, extractor, inputs):
    from PIL import Image
    from radial.stream_visual_slots import processor_plane
    from research.stream_writing_teacher import packed

    assert inputs.shape == (32, 32, 32)
    grid = (
        255
        - F.interpolate(inputs[:, None].float(), size=(64, 64), mode="bilinear", align_corners=False)[
            :, 0
        ]
        .round()
        .byte()
    )
    images = [Image.fromarray(z) for z in grid.cpu().numpy()]
    p, g = processor_plane(images)
    assert torch.equal(p, packed(grid).cpu())
    final, other = slots.features(p, g)
    out = extractor.merged(grid)
    perm = extractor.merged(grid.flip(0))
    report = []
    for orig, batch, flipped in zip((other[-1], final), out, perm, strict=True):
        truth = orig.reshape_as(batch).float()
        match = float(F.cosine_similarity(truth, batch, dim=-1).min())
        invariant = float(F.cosine_similarity(batch, flipped.flip(0), dim=-1).min())
        assert min(match, invariant) >= 0.999
        report.append(
            dict(
                count=batch.numel(),
                min_cos=match,
                max_abs=float((batch - truth).abs().max()),
                reversed_min_cos=invariant,
            )
        )
    return report


def panel(x, mean=None):
    return F.normalize(x - mean, dim=1) if mean is not None else F.normalize(x, dim=1)


def make_gallery(features, lengths, *, center=False):
    """Use boundaries alone to average references. Preserve original ordering."""
    begin = np.cumsum(np.r_[0, lengths.astype(np.int64)[:-1]])
    if lengths.ndim != 1 or int(lengths.sum()) != len(features) or min(lengths) < 1:
        raise ValueError("Invalid impression groups")
    ids = torch.tensor(begin, dtype=torch.long, device=features.device)
    original = features[ids]
    shift = original.mean(0, keepdim=True) if center else None
    one = panel(original, shift)
    total = one.clone()
    # Distinct groups for every row in an addition, in the supplied order.
    for j in range(1, int(max(lengths))):
        keep = torch.tensor(np.flatnonzero(lengths > j), device=features.device)
        total[keep] = total[keep] + panel(features[ids[keep] + j], shift)
    return one, F.normalize(total, dim=1), shift


def verify(x, n):
    if x.ndim != 2 or x.shape[0] != n or x.dtype != torch.float32:
        raise ValueError("Unexpected embedding")
    if not torch.isfinite(x).all() or (x.norm(dim=1) - 1).abs().max() > 1e-5:
        raise ValueError("Nonunit or nonfinite vector")


def top_five(q, k):
    if len(k) < 5 or q.dtype != torch.float32 or k.dtype != torch.float32:
        raise ValueError("Five float32 keys needed")
    # PyTorch max(dim) resolves equal maxima at the first position. Avoid
    # relying on topk for the identity of equal scores at the boundary.
    cos = q @ k.T
    positions = []
    scores = []
    for _ in range(5):
        value, index = cos.max(dim=1)
        positions.append(index)
        scores.append(value)
        cos.scatter_(1, index[:, None], -torch.inf)
    return torch.stack(positions, 1), torch.stack(scores, 1)


def measure(start):
    torch.cuda.synchronize()
    return perf_counter() - start


@torch.inference_mode()
def serve(model, active, keys, center):
    """Caller preloads unscaled input masks, keys, encoder and any shift."""

    def run(batches):
        return torch.cat([(panel(model(x), center) @ keys.T).argmax(1) for x in batches])

    result = {}
    answers = {}
    for tag, images, step in (("batch", active[:SAMPLES], BATCH), ("single", active[:64], 1)):
        frames = images.split(step)
        first = run(frames)
        torch.cuda.synchronize()
        raw = []
        hashes = []
        for _ in range(REPS):
            t = perf_counter()
            value = run(frames)
            elapsed = measure(t)
            if not torch.equal(value, first):
                raise ArithmeticError("Non-repeated serving result")
            raw.append(elapsed)
            hashes.append(sha256(value.cpu().numpy().astype("<i4").tobytes()).hexdigest())
        result[tag] = dict(
            n=len(images),
            step=step,
            times=raw,
            median=median(raw),
            queries_per_second=len(images) / median(raw),
            choices=hashes,
        )
        answers[tag] = first.cpu().numpy().astype("<i4")
    return result, answers
