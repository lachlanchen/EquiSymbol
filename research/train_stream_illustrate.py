"""Fit the two registered editorial layers with identical requests and minibatches."""

from __future__ import annotations
import hashlib
import math
import sys
import time
from types import SimpleNamespace

import numpy as np
from safetensors.torch import save_file, load_file
import torch
import cv2

from radial.stream_atlas import features
from radial.stream_illustrate import Edition
from research.stream_runtime import job
from research.stream_exam_kit import restore
from research.stream_legend import read, write, sha
from research.stream_foreign_features import resources
from research.stream_edition_data import (
    Schedule,
    PUBLIC,
    LOCAL,
    TASKS,
    DIR,
    SEED,
    SPLITS,
    confirm,
    CORPUS,
)
from research.check_stream_edition_data import REPLAY
from research.train_stream_interleaved import load_reader, load_fit, Cases
from research.stream_practice import STROKE

ARMS = ("ordinary", "pointer")
VIS = "4b4529032531791172ba0748612b5500126a74c205b65e6167116518236a3294"
LANG = "ae546d28e9f58ba1debf36e28667d1edd2305beb2cdec7b3d516896fd65724d2"
DATA = "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8"
AUDIT = "4e84144eb181894c5bdcec6464b083dfb021b731ec278adb9405be58146b144c"
SOURCES = [
    "research/train_stream_illustrate.py",
    "research/train_stream_interleaved.py",
    "research/stream_runtime.py",
    "research/stream_exam_kit.py",
    "research/check_stream_edition_data.py",
    "radial/stream_atlas.py",
    "radial/stream_interleaved.py",
    "radial/stream_illustrate.py",
    "radial/stream_mix_decode.py",
    "radial/stream_language.py",
]
CHOICE = PUBLIC / "choice.json"


def pin(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return PUBLIC / (arm + ".json")


def bindings():
    return {p: sha(p) for p in SOURCES}


def verify(data, replay):
    if data != DATA or replay != AUDIT or sha(REPLAY) != replay or sha(CORPUS) != data:
        raise ValueError("Archive binding")
    h = confirm(data)
    r = read(REPLAY)
    if (
        r["archive"] != data
        or r["script"] != sha(SOURCES[4])
        or r["cost"]["swap_bytes"]
        or h["shared_dev_images"]
    ):
        raise ValueError("Unverified source replay")
    for p in SPLITS:
        a = Schedule(p)
        seals = [a.seal(i) for i in ([1, 2, 3] if p == "fit" else [0])]
        if seals != h["orders"][p] or len(a.idx) != h["counts"][p]["separate_frames"]:
            raise ValueError("Sequence schedule changed")
        if np.any(a.idx["task"][::2]) or np.any(a.idx["task"][1::2] == 0):
            raise ValueError("Not one name per request")
    return h


def batch(data, rows, drawings, device):
    idx = data.idx
    # Both partitions share a single stream. Alias column names needed by
    # the earlier verified batch constructor without changing its implementation.
    fields = idx.dtype.fields
    aliases = {k: fields[k] for k in ("unique", "positions", "object", "task")}
    for tag in ("h", "v"):
        aliases.update({tag + u: fields[u] for u in ("prompt", "reply", "start")})
    view = idx.view(np.dtype(aliases))
    assert len(view) == len(idx)
    source = SimpleNamespace(ids={"h": data.ids, "v": data.ids}, idx=view, bank=data.bank)
    index = idx[rows]
    art = index["unique"] > 0
    if art.any() != art.all():
        raise ValueError("Mixed empty banks")
    b = Cases.batch(source, rows, drawings if art.any() else None, device)
    lens = torch.from_numpy(index["prompt"].astype(np.int64)).to(device, non_blocking=True)
    offset = b.slot - lens[b.owner] + 1
    return b, lens, offset, int(index["reply"].max())


def rate(k, total):
    if not 1 <= k <= total:
        raise ValueError("Outside fit")
    warm = math.ceil(0.05 * total)
    return 0.0005 * (
        k / warm if k <= warm else 0.55 + 0.45 * math.cos(math.pi * (k - warm) / (total - warm))
    )


def model(cfg, device, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    layer = load_fit("visual", VIS, LANG, STROKE, cfg, device)
    m = Edition(cfg, layer, copy=arm == "pointer").to(device)
    if m.learned != 1234177 + 123521 * (arm == "pointer"):
        raise ValueError("Capacity changed")
    return m


def run_epoch(net, table, m, data, ink, opt, epoch, k, total, start, logs):
    t = time.perf_counter()
    train = bool(epoch)
    m.train(train)
    count = np.bincount(data.idx["task"], minlength=len(TASKS))
    loss = torch.zeros(len(TASKS), dtype=torch.float64, device=table.device)
    padded = micro = actions = 0
    norms = []
    last = 0
    groups = data.groups(epoch)
    for j, g in enumerate(groups):
        if train:
            k += 1
            opt.param_groups[0]["lr"] = rate(k, total)
            opt.zero_grad(set_to_none=True)
        for rows in data.chunks(g):
            b, lens, offset, n = batch(data, rows, ink, table.device)
            padded += b.ids.numel()
            if b.ids.numel() > 8192:
                raise ArithmeticError("Oversize microbatch")
            actions += b.target.numel()
            micro += 1
            with torch.set_grad_enabled(train), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=train
            ):
                per = m.loss(net, table, b, lens, offset, n)
                value = per.sum() / len(g)
            if train:
                value.backward()
            loss.scatter_add_(0, b.group, per.detach().double())
        if train:
            norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            norms.append(norm.detach())
            if k in (1, 32) or k % 256 == 0 or j + 1 == len(groups):
                vals = torch.stack(norms)
                stats = resources(start)
                row = dict(
                    k=k,
                    fraction=(j + 1) / len(groups),
                    epoch=epoch,
                    lr=rate(k, total),
                    current=float(loss.sum()) / (last + len(g)),
                    seconds=stats["wall_seconds"],
                    allocation=stats["allocated"],
                    peak_norm=float(vals.max()),
                    mean_norm=float(vals.mean()),
                )
                logs.append(row)
                print(
                    k,
                    total,
                    round(row["current"], 6),
                    round(row["seconds"], 2),
                    row["allocation"],
                    round(row["peak_norm"], 3),
                    flush=True,
                )
                if stats["swap"] or stats["allocated"] > 19 * 2**30 or not math.isfinite(row["current"]):
                    raise ArithmeticError("Numerical or resource failure")
                norms = []
            last += len(g)
    torch.cuda.synchronize()
    if actions != int(data.idx["reply"].sum()):
        raise ArithmeticError("Supervision mismatch")
    values = loss.cpu().numpy()
    metrics = {q: float(v / n) for q, v, n in zip(TASKS, values, count, strict=True) if n}
    elapsed = time.perf_counter() - t
    score = float(values.sum() / count.sum())
    if not math.isfinite(score):
        raise ArithmeticError("Non-finite loss")
    return k, dict(
        n=int(count.sum()),
        role_titles=int(count[0]),
        loss=score,
        tasks=metrics,
        answer=float(values[1:].sum() / count[1:].sum()),
        title=metrics["title"],
        updates=len(groups) if train else 0,
        actions=actions,
        micro=micro,
        padded=padded,
        seconds=elapsed,
        throughput=padded / elapsed,
        order=data.seal(epoch)["digest"],
    )


def inventory(device):
    r = load_reader(STROKE, device)
    banks = {}
    summaries = {}
    for name in SPLITS:
        file = DIR / (name + ".ink.npy")
        x = torch.from_numpy(np.load(file, allow_pickle=False))
        z = features(r.model, x, r.views, cap=256).clone()
        banks[name] = z
        summaries[name] = dict(
            shapes=list(z.shape), values=hashlib.sha256(z.cpu().numpy()).hexdigest(), source=sha(file)
        )
    return banks, summaries


def train(arm, pin_data, pin_replay):
    path = pin(arm)
    target = LOCAL / arm
    if path.exists() or target.exists() or not __debug__:
        raise FileExistsError(path)
    start = time.perf_counter()
    cv2.setNumThreads(1)
    h = verify(pin_data, pin_replay)
    locks = bindings()
    total = sum(a["updates"] for a in h["orders"]["fit"])
    fit = Schedule("fit")
    dev = Schedule("dev")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with job(0.78) as w:
        if (
            w.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("Only one RTX 4090 in BF16")
        base = restore("chosen", LANG, w.device)
        net = base.net
        table = net.dic().detach()
        m = model(net.cfg, w.device, arm).requires_grad_(True)
        if net.training or base.head is not None or table.dtype != torch.float32:
            raise ValueError("Require the frozen base")
        banks, stats = inventory(w.device)
        opt = torch.optim.AdamW(
            m.parameters(), lr=rate(1, total), weight_decay=0.01, betas=(0.9, 0.95), fused=True
        )
        k = 0
        records = []
        logs = []
        target.mkdir()
        for epoch in [1, 2, 3]:
            k, progress = run_epoch(net, table, m, fit, banks["fit"], opt, epoch, k, total, start, logs)
            _, result = run_epoch(net, table, m, dev, banks["dev"], None, 0, k, total, start, None)
            f = target / (str(epoch) + ".safetensors")
            if not all(torch.isfinite(p).all() for p in m.parameters()):
                raise ArithmeticError("Non-finite state")
            save_file({k: v.detach().contiguous().cpu() for k, v in m.state_dict().items()}, str(f))
            step = dict(
                step=k,
                epoch=epoch,
                training=progress,
                dev=result,
                file=str(f),
                sha=sha(f),
                size=f.stat().st_size,
            )
            records.append(step)
            print("calibration", epoch, result["loss"], result["tasks"], step["sha"], flush=True)
        if k != total or any(p.grad is not None for p in net.parameters()):
            raise ArithmeticError("Optimizer scope")
        pick = min(records, key=lambda q: (q["dev"]["loss"], q["epoch"]))
        m.load_state_dict(load_file(pick["file"]), strict=True)
        _, replay = run_epoch(net, table, m, dev, banks["dev"], None, 0, k, total, start, None)
        if (
            abs(pick["dev"]["loss"] - replay["loss"]) > 1e-6
            or locks != bindings()
            or verify(DATA, AUDIT) != h
        ):
            raise ArithmeticError("Terminal replay")
        bounds = resources(start)
        if bounds["swap"] or bounds["allocated"] > 19 * 2**30 or bounds["wall_seconds"] > 14400:
            raise RuntimeError("Fit outside resource bounds")
        write(
            path,
            dict(
                arm=arm,
                n=m.learned,
                seed=SEED,
                version=torch.__version__,
                steps=k,
                parent=base.census(),
                inputs=locks,
                data=DATA,
                replay=AUDIT,
                descriptors=stats,
                arts=VIS,
                language=LANG,
                atlas=STROKE,
                epochs=records,
                pick=pick["epoch"],
                loss=pick["dev"]["loss"],
                weights=pick["sha"],
                file=pick["file"],
                reload=replay,
                learning=logs,
                resources=bounds,
            ),
        )
        print("trained", arm, k, sha(path), pick["sha"], bounds, flush=True)


def verified(arm, seal):
    p = pin(arm)
    if not seal or sha(p) != seal:
        raise ValueError("Fit pin mismatch")
    x = read(p)
    pick = min(x["epochs"], key=lambda v: (v["dev"]["loss"], v["epoch"]))
    if (
        x["arm"] != arm
        or x["inputs"] != bindings()
        or x["weights"] != sha(x["file"])
        or x["weights"] != pick["sha"]
        or x["loss"] != pick["dev"]["loss"]
        or x["pick"] != pick["epoch"]
        or x["data"] != DATA
    ):
        raise ValueError("Invalid editorial state")
    return x


def choose(a, b):
    if CHOICE.exists():
        raise FileExistsError(CHOICE)
    fits = dict(zip(ARMS, [a, b]))
    arms = {k: verified(k, v) for k, v in fits.items()}
    verify(DATA, AUDIT)
    if any(
        arms["ordinary"][k] != arms["pointer"][k]
        for k in (
            "atlas",
            "descriptors",
            "steps",
            "language",
            "arts",
            "parent",
            "data",
            "replay",
            "inputs",
            "seed",
        )
    ):
        raise ValueError("Not matched")
    loss = {k: q["loss"] for k, q in arms.items()}
    best = min(ARMS, key=lambda k: (loss[k], arms[k]["n"]))
    write(
        CHOICE,
        dict(
            arms=fits,
            loss=loss,
            choice=best,
            selected=arms[best]["weights"],
            data=DATA,
            inputs=bindings(),
        ),
    )
    print("choice", sha(CHOICE), loss, best)


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        choose(*sys.argv[2:])
    else:
        train(*sys.argv[1:])
