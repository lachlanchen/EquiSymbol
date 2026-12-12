"""Train on 20,400 identities, then compile a different, label-free memory."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file, load_file
from torch import nn
from torch.nn import functional as F
from radial.stream_typebank import Encoder, compile_bank, Table
from research.stream_print_bank import PROOF, PLAN, SEED, PRIVATE, PUBLIC, BANK, OPT, check
from research.stream_legend import sha, write, read
from research.stream_runtime import job

PINS = "3ff64ab8f35d17f4df2b1d56a7378f35d6f6c45aefbf9f08ef7cf53385fdad16"
UPDATES = 32768
B = 320
STATE = PRIVATE / "reader.safetensors"
MEANS = PRIVATE / "means.safetensors"
FIT = PUBLIC / "fit.json"
RECIPE = (
    Path(__file__),
    PROOF,
    PUBLIC / "plan.md",
    Path("research/stream_print_bank.py"),
    Path("research/stream_runtime.py"),
    Path("radial/stream_atlas.py"),
    Path("radial/stream_typebank.py"),
    Path("radial/stream_factor_code.py"),
)


def bindings():
    return {str(p): sha(p) for p in RECIPE}


def restore(pin):
    if sha(FIT) != pin:
        raise ValueError("unverified end state")
    r = read(FIT)
    if (
        r["bindings"] != bindings()
        or r["protocol"] != PLAN
        or r["material"] != PINS
        or r["state"] != sha(STATE)
        or r["means"] != sha(MEANS)
        or r["updates"] != UPDATES
        or r["cost"]["swap"]
    ):
        raise ValueError("changed model, method or state")
    net = Encoder()
    net.load_state_dict(load_file(STATE))
    keys = load_file(MEANS)["vectors"]
    table = Table(keys)
    if table.sha != r["bank"]:
        raise ValueError("different visual index")
    return net.eval(), table


def lattice(device):
    grid = (torch.arange(48, device=device) + 0.5) / 24.0 - 1.0
    return torch.stack(torch.meshgrid(grid, grid, indexing="xy"), -1)[None]


def distort(z, base, rng):
    """Variations of letterpress ink. No tokens or identity information."""
    b = len(z)

    def u(*shape):
        return torch.rand(*shape, device=z.device, generator=rng)

    a = u(28, b, 1, 1)
    x, y = base[..., 0], base[..., 1]
    sx = 0.85 + 0.46 * a[0]
    sy = sx * (0.84 + 0.32 * a[1])
    angle = (a[2] - 0.5) * 0.21
    dx, dy = (a[3] - 0.5) * 0.27, (a[4] - 0.5) * 0.27
    skew = (a[5] - 0.5) * 0.16
    corr = x * y
    px = sx * x + (angle + skew) * y + dx + 0.09 * (a[6] - 0.5) * corr
    py = sy * y - angle * x + dy + 0.09 * (a[7] - 0.5) * corr
    warped = F.grid_sample(
        z[:, None].float() / 255.0, torch.stack((px, py), 3), mode="bilinear", align_corners=False
    )
    avg = F.avg_pool2d(warped, 3, 1, 1)[:, 0]
    bold = F.max_pool2d(warped, 3, 1, 1)[:, 0]
    fine = -F.max_pool2d(-warped, 3, 1, 1)[:, 0]
    v = warped[:, 0]
    strength = torch.where(a[8] > 0.45, 0.63, 0.41) * a[9]
    v = v.lerp(torch.where(a[8] > 0.45, bold, fine), strength)
    v = v.lerp(avg, 0.56 * a[10] * a[10])
    # A noisy ruling or a sliver of the neighboring column may enter the crop.
    rule = (x - 0.96 * torch.sign(a[11] - 0.5) + 0.23 * (a[12] - 0.5) + 0.09 * (a[13] - 0.5) * y).abs()
    foot = (y - 0.96 * torch.sign(a[14] - 0.5) + 0.2 * (a[15] - 0.5) + 0.09 * (a[16] - 0.5) * x).abs()
    edge = ((rule < 0.016 + 0.043 * a[17]) & (a[18] < 0.25)) | ((foot < 0.03) & (a[19] < 0.14))
    cutoff = torch.maximum(x.abs(), y.abs()) > 0.83 + a[20] * 0.4
    noise = u(b, 48, 48)
    v = torch.where(edge, torch.maximum(v, 0.4 + 0.6 * a[21]), v)
    v = torch.where(cutoff & (noise < 0.55), 0.2 * v, v)
    v = v * (0.7 + a[22] * 0.58) + (a[23] - 0.29) * 0.19
    v = v + (noise - 0.5) * (0.04 + 0.46 * a[24] ** 2)
    v = torch.where(noise < 0.027 * a[25] ** 3, 1.0 - v, v)
    return v.clamp_(0.0, 1.0)[:, None]


def schedule(step):
    return (
        0.0026 * min(step / 1024, 1.0) * (0.04 + 0.96 * (0.5 + 0.5 * math.cos(math.pi * step / UPDATES)))
    )


def draw_order(count, manuscript, rng, batch=B, steps=UPDATES):
    def rand(n, w):
        return torch.randint(n, (steps, w), generator=rng, device=manuscript.device)

    sub = torch.nonzero(manuscript).flatten()
    if len(sub) == 0 or count != len(manuscript) or batch % 4:
        raise ValueError("source mix")
    return torch.cat((rand(count, batch * 3 // 4), sub[rand(len(sub), batch // 4)]), dim=-1)


def objective(features, proxy, y):
    with torch.autocast(device_type=features.device.type, enabled=False):
        scaled = F.normalize(proxy.float(), dim=1)
        scores = torch.mm(features.float(), scaled.T) * 40.0
        return F.cross_entropy(scores, y), scores.detach().argmax(1).eq(y).float().mean()


def train(device, n):
    torch.manual_seed(SEED)
    rng = torch.Generator(device=device).manual_seed(SEED)
    with np.load(OPT, allow_pickle=False) as data:
        x = torch.tensor(data["images"], device=device)
        y = torch.tensor(data["categories"], device=device, dtype=torch.long)
        manuscript = torch.tensor(data["manuscript"], device=device)
        if (
            len(y) != n["training_images"]
            or int(manuscript.sum()) != n["training_manuscript"]
            or not torch.equal(y.unique(), torch.arange(n["training_classes"], device=device))
        ):
            raise ValueError("fit input changed")
    ix = draw_order(len(y), manuscript, rng)
    sample_hash = hashlib.sha256(ix.cpu().numpy().astype("<i4")).hexdigest()
    base = lattice(device)
    net = Encoder().to(device=device, memory_format=torch.channels_last).train()
    proxy = nn.Parameter(torch.empty(n["training_classes"], net.output, device=device))
    nn.init.normal_(proxy, std=0.06)
    params = [*net.parameters(), proxy]
    optimizer = torch.optim.AdamW(
        params, lr=schedule(1), weight_decay=0.02, betas=(0.9, 0.99), fused=True
    )
    clock = time.perf_counter()
    acc = torch.zeros(3, device=device)
    prev = 0
    stats = []
    for t, j in enumerate(ix, 1):
        optimizer.param_groups[0]["lr"] = schedule(t)
        optimizer.zero_grad(set_to_none=True)
        im = distort(x[j], base, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = net(im)
        loss, top = objective(h, proxy, y[j])
        loss.backward()
        grad = nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
        optimizer.step()
        acc += torch.stack((loss.detach(), top, grad))
        if t in (1, 16, 64) or t % 256 == 0:
            if not acc.isfinite().all():
                raise ArithmeticError("non-finite update")
            ce, correct, norm = (acc / (t - prev)).tolist()
            event = dict(
                step=t,
                interval=t - prev,
                loss=ce,
                top1=correct,
                gradient=norm,
                rate=schedule(t),
                seconds=time.perf_counter() - clock,
                peak=torch.cuda.max_memory_allocated(),
            )
            stats.append(event)
            print(
                t,
                round(ce, 5),
                round(correct, 5),
                round(event["seconds"], 1),
                int(event["peak"] / 2**20),
                flush=True,
            )
            if event["peak"] > 12 * 2**30:
                raise MemoryError("device limit")
            acc.zero_()
            prev = t
    terminal = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in terminal.values()):
        raise ArithmeticError("bad terminal state")
    save_file(terminal, str(STATE))
    return dict(
        updates=UPDATES,
        sampling=sample_hash,
        samples=int(ix.numel()),
        log=stats,
        parameters=sum(p.numel() for p in net.parameters()),
        discarded_proxy=proxy.numel(),
        state=sha(STATE),
        state_bytes=STATE.stat().st_size,
        training_time=time.perf_counter() - clock,
    )


@torch.inference_mode()
def compile_index(device, n, trained):
    # A fresh instance and frozen statistics separate fitting from reference enrollment.
    if sha(STATE) != trained["state"]:
        raise ValueError("wrong weights")
    start = time.perf_counter()
    net = Encoder().eval()
    net.load_state_dict(load_file(STATE))
    net.to(device=device, memory_format=torch.channels_last)
    check(PINS, BANK)
    with np.load(BANK, allow_pickle=False) as db:
        vectors = compile_bank(net, db["images"], db["addresses"], n["identities"])
    table = Table(vectors)
    save_file(dict(vectors=vectors), str(MEANS))
    return dict(
        bank=table.sha,
        means=sha(MEANS),
        mean_elements=vectors.numel(),
        means_bytes=MEANS.stat().st_size,
        enroll_time=time.perf_counter() - start,
    )


def run(external):
    opened = time.perf_counter()
    if external != PINS:
        raise ValueError("untrusted source")
    if any(p.exists() for p in (FIT, MEANS, STATE)):
        raise FileExistsError("fit already exists")
    hardware = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        -1
    ].strip("/")
    quota, period = map(int, (hardware / "cpu.max").read_text().split())

    def measure(name):
        return int((hardware / name).read_text())

    if measure("memory.max") > 12 * 2**30 or quota > 3 * period or measure("memory.swap.max") != 0:
        raise RuntimeError("host bounds")
    b = bindings()
    n = check(external, OPT)
    with job(fraction=0.49) as owner:
        if owner.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("board guard")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        train_info = train(owner.device, n)
        index = compile_index(owner.device, n, train_info)
        use = owner.usage()
    if b != bindings() or measure("memory.swap.peak") or use[0]["peak"] > 12 * 2**30:
        raise RuntimeError("changed recipe or exceeded limits")
    cost = dict(
        swap=measure("memory.swap.peak"),
        peak=measure("memory.peak"),
        gpu=use,
        seconds=time.perf_counter() - opened,
        version=str(torch.__version__),
        invocation=os.environ.get("INVOCATION_ID"),
    )
    write(
        FIT, dict(material=PINS, protocol=PLAN, bindings=b, seed=SEED, **train_info, **index, cost=cost)
    )
    print(sha(FIT), train_info["state"], index["means"], cost)


if __name__ == "__main__":
    run(sys.argv[1])
