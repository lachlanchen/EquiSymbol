"""Train the recurrent encoder on the unchanged 10,485,760 original presentations."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file, load_file
from torch import nn
from radial.stream_stroke_recurrence import Strokes, optical_model
from radial.stream_typebank import Table, compile_bank
from research import reserve_stream_stroke_recurrence as data
from research import train_stream_typebank as original
from research.train_stream_typebank import (
    UPDATES,
    draw_order,
    lattice,
    distort,
    schedule,
    objective,
    PINS,
)
from research.stream_print_bank import SEED, check, OPT, BANK
from research.stream_legend import sha, write, read
from research.stream_runtime import job

RESERVED = "b96f60e0f3adaccb7c3354459838aa3f00830b9db6656dd3b89a4431f668626f"
PRIVATE = data.LOCAL
STATE = PRIVATE / "reader.safetensors"
MEANS = PRIVATE / "means.safetensors"
FIT = data.SOURCE / "fit.json"


def bindings():
    paths = [
        Path(__file__),
        Path(data.__file__),
        Path(original.__file__),
        data.SOURCE / "design.md",
        data.DATA,
        original.FIT,
        *original.RECIPE,
        Path("radial/stream_stroke_recurrence.py"),
    ]
    return {str(p): sha(p) for p in paths}


def restore(pin):
    if sha(FIT) != pin:
        raise ValueError("model digest")
    r = read(FIT)
    if (
        r["bindings"] != bindings()
        or r["protocol"] != data.PLAN
        or r["sampling"] != read(original.FIT)["sampling"]
        or r["sources"] != RESERVED
        or r["material"] != PINS
        or r["large"] != data.LARGE
        or r["updates"] != UPDATES
        or r["cost"]["swap"]
        or sha(MEANS) != r["means"]
    ):
        raise ValueError("source or training mismatch")
    net = optical_model(STATE, r["state"]).net
    table = Table(load_file(MEANS)["vectors"])
    assert r["bank"] == table.sha
    return net, table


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
    net = Strokes().to(device=device, memory_format=torch.channels_last).train()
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
        buffer_elements=sum(b.numel() for b in net.buffers()),
        buffer_bytes=sum(b.numel() * b.element_size() for b in net.buffers()),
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
    net = Strokes().eval()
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
    if not __debug__ or external != RESERVED:
        raise ValueError("untrusted source")
    if any(p.exists() for p in (FIT, MEANS, STATE)):
        raise FileExistsError("fit already exists")
    hardware = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
        -1
    ].strip("/")
    quota, period = map(int, (hardware / "cpu.max").read_text().split())

    def measure(name):
        return int((hardware / name).read_text())

    if measure("memory.max") > 12 * 2**30 or quota > 2 * period or measure("memory.swap.max") != 0:
        raise RuntimeError("host bounds")
    b = bindings()
    data.authenticate(RESERVED)
    reference = read(original.FIT)
    if (
        sha(original.FIT) != data.LARGE
        or original.bindings() != reference["bindings"]
        or not reference["updates"] == UPDATES == 32768
        or original.B != 320
        or reference["seed"] != SEED
    ):
        raise ValueError("large fit changed")
    n = check(PINS, OPT)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with job(fraction=0.49) as owner:
        if owner.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("board guard")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        train_info = train(owner.device, n)
        if (
            train_info["sampling"] != reference["sampling"]
            or train_info["samples"] != reference["samples"]
            or train_info["parameters"] != 8004
            or train_info["discarded_proxy"] != reference["discarded_proxy"]
        ):
            raise ValueError("sampling or budget mismatch")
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
        FIT,
        dict(
            material=PINS,
            protocol=data.PLAN,
            large=data.LARGE,
            sources=RESERVED,
            bindings=b,
            seed=SEED,
            **train_info,
            **index,
            cost=cost,
        ),
    )
    print(sha(FIT), train_info["state"], index["means"], cost)


if __name__ == "__main__":
    run(sys.argv[1])
