"""Fit centres directly on rubbings. No modern letter, trace or held table is an input."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import math
import os
import string
import time
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageFont, ImageDraw
from safetensors.torch import load_file, save_file

from radial.stream_rubbing_camera import Locator, plane
from research.stream_impression_loss import truth_maps, overlap
from research.stream_rubbings import SOURCE, ROOT, PUBLIC, verify, examples, source, sha, write
from research.stream_rubbing_baselines import BENCH, PIN, choose
from research.stream_runtime import job
from research.stream_tablets import pictures, SOURCES
from research.stream_legend import FONTROOT
from research.emit_stream_inline import cpu, receipt

BASE = "62e0a0bc284d8c2944011d265508d71e94b08456da0852d2a26660490b97b14c"
CLAY = "d7f622a8bdd8d1e6ad6167d200aec53292adcb1f90292f4ff64a09050fa83282"
SEED = 20261230
STEPS = 16384
SIDE = 320
BATCH = 16
SHORT = 512
FONT = FONTROOT / "opentype/noto/NotoSansCJK-Regular.ttc"
STATE = ROOT / "camera.safetensors"
BUNDLE = ROOT / "camera.json"
ADMIT = PUBLIC / "preflight.json"
FIT = PUBLIC / "fit.json"


def bindings():
    classical = verify(BENCH, BASE)
    if (
        sha(SOURCES) != CLAY
        or classical["code"] != sha("research/stream_rubbing_baselines.py")
        or classical["source"] != PIN
    ):
        raise ValueError("Unexpected enrolment")
    return {
        str(p): sha(p)
        for p in (
            Path(__file__),
            "radial/stream_rubbing_camera.py",
            "radial/stream_locator.py",
            "research/stream_impression_loss.py",
            "research/stream_runtime.py",
            "research/stream_rubbings.py",
            "research/stream_localization.py",
            "research/stream_rubbing_baselines.py",
            "research/stream_tablets.py",
            "tests/test_stream_rubbing_camera.py",
            BENCH,
            SOURCES,
            SOURCE,
            FONT,
        )
    }


def typeset(seed, n=124):
    rng = np.random.default_rng(seed)
    for j in range(n):
        im = Image.new("L", (512, 512), int(rng.integers(210, 256)))
        draw = ImageDraw.Draw(im)
        size = int(rng.integers(19, 85))
        f = ImageFont.truetype(str(FONT), size, index=2, layout_engine=ImageFont.Layout.BASIC)
        advance = size + int(rng.integers(0, 12))
        for y in range(10, 512 - size, advance):
            count = int(rng.integers(1, 512 // size + 1))
            row = (
                "".join(chr(n) for n in rng.integers(19968, 40870, count))
                if j % 2
                else "".join(rng.choice(list(string.ascii_letters + " 0123456789"), count * 2))
            )
            draw.text((5, y), row, font=f, fill=int(rng.integers(0, 90)))
        yield im


def packed(info, device, small=False):
    # Only 8,485 uint8 squares and their training coordinates reside on the card.
    n = info["parts"]["train"]["count"] if not small else 16
    k = info["parts"]["train"]["maximum"]
    bg = 155 if not small else 4
    storage = torch.empty(n + bg, 512, 512, dtype=torch.uint8, device=device)
    coords = np.zeros((n + bg, k, 5), dtype=np.float32)
    records = examples(info, "train")
    h = hashlib.sha256()

    def store(i, pic):
        data, geo = plane(pic, SHORT)
        storage[i].copy_(torch.from_numpy(data.copy()))
        h.update(data.tobytes())
        return geo

    for i in range(n):
        _, im, rec = next(records)
        x, y, a, b, w, t = store(i, im)
        for j, site in enumerate(rec["sites"]):
            left, top, right, bottom = site["box"]
            coords[i, j, :4] = (
                x + (left + right) * a * 0.5 / w,
                y + (top + bottom) * b * 0.5 / t,
                (right - left) * a / w,
                (bottom - top) * b / t,
            )
    records.close()
    written = n
    if not small:
        for _, im in pictures("fit", CLAY):
            store(written, im)
            written += 1
    for im in typeset(SEED, 4 if small else 124):
        store(written, im)
        written += 1
    if written != n + bg:
        raise ValueError("training count")
    h.update(coords.tobytes())
    return storage, torch.from_numpy(coords).to(device), n, h.hexdigest()


def remap(boxes, middle, slope, flip):
    c = (boxes[:, :, :2] - middle[:, None]) * slope[:, None] * flip[:, None] + SIDE * 0.5
    w = boxes[:, :, 2:4] * slope[:, None]
    good = (((c >= 0) & (c < SIDE) & (w >= 2)).all(-1))[:, :, None]
    return torch.cat((c, w, boxes[:, :, 4:]), -1) * good


@torch.no_grad()
def draw(storage, coords, n, steps):
    device = storage.device

    def uniform(*shape):
        return torch.rand(*shape, device=device)

    b = BATCH
    # Fourteen randomly drawn rubbings. Two additional examples alternate across unrelated material.
    ix = steps
    frames = storage.index_select(0, ix).unsqueeze(1).float()
    boxes = coords.index_select(0, ix)
    counts = (boxes[:, :, 2] > 0).sum(1)
    address = (uniform(b) * counts).long()
    centre = boxes[torch.arange(b, device=device), address, :2]
    zoom = (uniform(b, 1) < 0.72) & (ix < n)[:, None]
    mag = torch.where(zoom, 0.78 + uniform(b, 1) * 1.14, 0.48 + uniform(b, 1) * 0.17)
    slope = mag * (0.94 + 0.12 * uniform(b, 2))
    flip = 1.0 - 2.0 * (uniform(b, 2) < 0.4).float()
    middle = torch.where(
        zoom, centre + (uniform(b, 2) - 0.5) * 0.69 * SIDE / slope, 256.0 + (uniform(b, 2) - 0.5) * 45
    )
    mapped = remap(boxes, middle, slope, flip)
    inv = (SIDE / SHORT) * flip / slope
    transform = torch.cat((torch.diag_embed(inv), (middle * (2.0 / SHORT) - 1.0)[:, :, None]), 2)
    grid = F.affine_grid(transform, (b, 1, SIDE, SIDE), align_corners=False)
    paper = F.grid_sample(frames - 255.0, grid, align_corners=False) + 255.0
    noise = torch.randn_like(paper) * (uniform(b, 1, 1, 1) * 9.0)
    image = (
        (paper - 127.5) * (0.7 + uniform(b, 1, 1, 1) * 0.65)
        + 127.5
        + (uniform(b, 1, 1, 1) - 0.5) * 57
        + noise
    )
    return image.clamp_(0, 255), mapped


def losses(net, x, boxes):
    center, side, quality = net(x)
    peak, valid, truth, w = truth_maps(boxes, torch.ones_like(center[:, 0]))
    n = w.sum().clamp_min(1.0)
    logits = center.float().flatten(1)
    error = F.binary_cross_entropy_with_logits(logits, peak, reduction="none")
    location = (error * (logits.sigmoid() - peak).square() * valid).sum() / n
    distances = side.float().flatten(2).transpose(1, 2)
    iou = overlap(distances, truth)
    penalty = F.smooth_l1_loss(torch.log(distances), torch.log(truth), reduction="none", beta=0.25)
    geometry = ((1.0 - iou + 0.25 * penalty.mean(-1)) * w).sum() / n
    calibrated = (
        F.binary_cross_entropy_with_logits(quality.float().flatten(1), iou.detach(), reduction="none")
        * w
    ).sum() / n
    total = location + 1.25 * geometry + 0.30 * calibrated
    return torch.stack((total, location, geometry, calibrated, (w * iou).sum() / n))


def schedule(i):
    return 0.002 * min(i / 800.0, 1.0) * (0.03 + 0.97 * (0.5 + 0.5 * math.cos(math.pi * i / STEPS)))


def orders(n, total, dev):
    return torch.cat(
        (torch.randint(n, (STEPS, 14), device=dev), torch.randint(n, total, (STEPS, 2), device=dev)), 1
    )


def probe():
    start = time.perf_counter()
    cg = cpu()
    if ADMIT.exists():
        raise FileExistsError(ADMIT)
    pins = bindings()
    info = source(PIN)
    torch.manual_seed(SEED)
    model = Locator()
    params = sum(p.numel() for p in model.parameters())
    storage, coords, n, fingerprint = packed(info, "cpu", True)
    index = orders(n, len(storage), "cpu")
    x, b = draw(storage, coords, n, index[0])
    objective = losses(model, x, b)
    objective[0].backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
    assert 1000 < params < 2000000 and norm > 0 and all(p.grad is not None for p in model.parameters())
    assert (b[:14, :, 2] > 0).any() and not b[14:].any()
    write(
        ADMIT,
        dict(
            bindings=pins,
            sample=fingerprint,
            objective=objective.detach().tolist(),
            gradient=norm,
            parameters=params,
            resources=receipt(cg, start),
        ),
    )
    print(sha(ADMIT), norm, params)


def train(device, info):
    init = time.perf_counter()
    storage, coords, n, fingerprint = packed(info, device)
    prepared = time.perf_counter() - init
    torch.manual_seed(SEED)
    series = orders(n, len(storage), device)
    net = Locator().to(device, memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.002, betas=(0.9, 0.99), weight_decay=0.012, fused=True
    )
    avg = torch.zeros(5, device=device)
    log = []
    previous = 0
    start = time.perf_counter()
    for i in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = schedule(i)
        x, b = draw(storage, coords, n, series[i - 1])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = losses(net, x, b)
        loss[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for old, cur in zip(ema.state_dict().values(), net.state_dict().values(), strict=True):
                if old.is_floating_point():
                    old.lerp_(cur, max(0.004, 2.0 / (i + 1)))
                else:
                    old.copy_(cur)
            avg.add_(loss.detach())
        if i in (1, 16, 64) or not i % 256:
            values = (avg / (i - previous)).tolist()
            avg.zero_()
            previous = i
            if not np.isfinite(values).all():
                raise ArithmeticError("nonfinite loss")
            seconds = time.perf_counter() - start
            log.append(dict(step=i, seconds=seconds, loss=values, norm=float(norm), lr=schedule(i)))
            print(
                i,
                round(values[0], 4),
                round(values[-1], 4),
                round(seconds, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(STATE))
    return dict(
        data=fingerprint,
        index=hashlib.sha256(series.cpu().numpy().tobytes()).hexdigest(),
        seconds=time.perf_counter() - start,
        prep_seconds=prepared,
        updates=STEPS,
        draws=BATCH * STEPS,
        log=log,
        parameters=sum(p.numel() for p in net.parameters()),
        weights=sha(STATE),
        bytes=STATE.stat().st_size,
    )


def run(pin):
    if any(p.exists() for p in (STATE, BUNDLE, FIT)):
        raise FileExistsError("Model already present")
    begin = time.perf_counter()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (cg / "cpu.max").read_text().split())
    if (
        quota > 3 * period
        or int((cg / "memory.max").read_text()) > 12 * 2**30
        or int((cg / "memory.swap.max").read_text())
    ):
        raise ValueError("exceeded ceilings")
    admission = verify(ADMIT, pin)
    pins = bindings()
    if admission["bindings"] != pins:
        raise ValueError("preflight invalidated")
    info = source(PIN)
    with job(0.64) as owner:
        if owner.world != 1:
            raise ValueError("one board")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = True
        training = train(owner.device, info)
        net = Locator()
        net.load_state_dict(load_file(str(STATE)))
        net.eval().to(device=owner.device, memory_format=torch.channels_last)
        calibration = choose(net, info)
        costs = owner.usage()
    if (
        pins != bindings()
        or training["parameters"] != admission["parameters"]
        or costs[0]["peak"] > 16 * 2**30
    ):
        raise ValueError("fit limits or bindings")
    write(
        BUNDLE,
        dict(
            weights=training["weights"],
            cut=calibration["choice"]["cut"],
            levels=calibration["choice"]["levels"],
        ),
    )
    write(
        FIT,
        dict(
            admission=pin,
            binding=pins,
            training=training,
            calibration=calibration,
            camera=sha(BUNDLE),
            gpu=costs,
            cost=dict(
                peak=int((cg / "memory.peak").read_text()),
                swap=int((cg / "memory.swap.peak").read_text()),
                wall=time.perf_counter() - begin,
            ),
            seed=SEED,
            invocation=os.environ.get("INVOCATION_ID"),
        ),
    )
    print(sha(FIT), sha(BUNDLE), calibration["choice"], costs, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "probe":
        probe()
    else:
        run(sys.argv[1])
