"""Fit one controlled interval reader. No evaluation or model selection here."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
import math
import sys
import cv2
import torch
import numpy as np
from safetensors.torch import save_file, load_file

from radial.stream_selection_base import Core, frozen, PIN, PREFIX, CHECKPOINT, CARD
from radial.stream_visual_selection import ARMS, Selector, Batch, objective, multiple
from research import prepare_stream_visual_selection as material
from research.verify_stream_visual_selection import manifest
from research.stream_legend import sha, write, read
from research.stream_foreign_features import resources
from research.stream_runtime import job

CEILING = 16384
FILES = (
    "radial/stream_selection_base.py",
    "radial/stream_selection_input.py",
    "radial/stream_visual_selection.py",
    "radial/stream_language.py",
    "radial/ink_model.py",
    "research/prepare_stream_visual_selection.py",
    "research/verify_stream_visual_selection.py",
    "research/train_stream_visual_selection.py",
    "research/stream_runtime.py",
    "research/stream_foreign_features.py",
)


def fit(arm):
    if arm not in ARMS:
        raise ValueError("Unknown reader")
    return PREFIX / f"fit-{arm}.json"


def pins():
    if not __debug__ or sha(CARD) != PIN or PIN != material.BASE:
        raise ValueError("Need the designated native model")
    return {f: sha(f) for f in FILES}


def check(arm, pin):
    path = fit(arm)
    if not pin or sha(path) != pin:
        raise ValueError("Supply the signed terminal reader")
    x = read(path)
    assert x["bindings"] == pins() and x["weights"] == sha(x["file"])
    assert x["order"] == read(material.MATERIAL)["order"] and sha(material.MATERIAL) == x["material"]
    assert x["arm"] == arm and x["steps"] == x["order"]["updates"] and x["cost"]["swap"] == 0
    return x


def gather(values, rows, width, base, amount):
    cols = np.arange(width)[None, :]
    at = np.minimum(cols, rows[amount].astype(np.int64)[:, None] - 1)
    return values[rows[base][:, None] + at]


def batch(sheet, indices):
    rows = sheet.idx[indices]
    sizes = np.column_stack((rows["q"], rows["n"])).astype("i4")
    lengths = sizes[:, 1, None]
    t = multiple(int(rows["n"].max()))
    m = multiple(int(rows["m"].max()))
    qpad = int(np.where(rows["q"] < rows["n"], rows["q"], 0).max())
    view = gather(sheet.frames, rows, t, "cells", "n").astype("i4")
    view[np.arange(t)[None, :] >= lengths] = 0
    words = gather(sheet.words, rows, m, "tokens", "m").astype("i4")
    words[np.arange(m)[None, :] >= rows["m"][:, None]] = 0
    z = int(rows["count"].max())
    gold = gather(sheet.gold, rows, z, "targets", "count").astype("i8")
    gold[np.arange(z)[None, :] >= rows["count"][:, None]] = -1
    return Batch(
        torch.from_numpy(words),
        torch.from_numpy(view),
        torch.from_numpy(sizes),
        qpad,
        torch.from_numpy(gold),
    )


def chunks(sheet, indices):
    r = sheet.idx[indices]
    largest = multiple(int(max(r["n"].max(), r["m"].max())))
    size = max(1, CEILING // largest)
    for k in range(0, len(indices), size):
        yield indices[k : k + size]


def rate(step, total):
    warmup = max(1, total // 20)
    portion = (
        step / warmup
        if step <= warmup
        else 0.55 + 0.45 * math.cos(math.pi * (step - warmup) / (total - warmup))
    )
    return 0.0005 * portion


def train(arm, data, verified):
    start = perf_counter()
    cv2.setNumThreads(1)
    path = fit(arm)
    file = CHECKPOINT / f"{arm}.safetensors"
    if path.exists() or file.exists():
        raise FileExistsError("Terminal checkpoint already exists")
    m = manifest(data, verified)
    checked = pins()
    assert sha(material.MATERIAL) == data
    sheet = material.Data()
    order = sheet.batches()
    assert sheet.plan() == m["order"]
    total = len(order)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with job(0.78) as worker:
        if (
            worker.world != 1
            or "4090" not in torch.cuda.get_device_name()
            or not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("Single 4090 required")
        dev = worker.device
        net = None
        old = dict(card=None, weights=None, parameters=0)
        if arm != "optical":
            net, summary = frozen(dev)
            old = dict(card=PIN, **summary)
        torch.manual_seed(material.SEED)
        layer = Selector(arm)
        orig = {n: p.detach().clone() for n, p in layer.named_parameters()}
        layer = layer.train().to(dev)
        model = Core(layer, net)
        weights = sum(t.numel() for t in layer.parameters())
        raster = torch.from_numpy(sheet.table).to(dev)
        opt = torch.optim.AdamW(
            layer.parameters(), lr=rate(1, total), fused=True, betas=(0.9, 0.95), weight_decay=0.01
        )
        log = []
        seen = sites = pieces = 0
        tag = sha256()
        print(
            "ready", arm, total, weights, old["parameters"], round(perf_counter() - start, 2), flush=True
        )
        sums = torch.zeros(4, device=dev, dtype=torch.float64)
        for step, g in enumerate(order, 1):
            tag.update(np.asarray([len(g), *g], dtype="<u4").tobytes())
            opt.zero_grad(set_to_none=True)
            lr = rate(step, total)
            opt.param_groups[0]["lr"] = lr
            for go in chunks(sheet, g):
                a = batch(sheet, go).to(dev)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y = model(a, raster)
                costs = objective(y, a.gold)
                (costs.sum() / len(g)).backward()
                with torch.no_grad():
                    exact = (y.argmax(-1, keepdim=True) == a.gold).any(1)
                    sums[0] += costs.detach().sum()
                    sums[1] += exact.sum()
                    sums[2] += len(go)
                seen += len(go)
                sites += int(sheet.idx["n"][go].sum())
                pieces += int(sheet.idx["m"][go].sum())
            norm = torch.nn.utils.clip_grad_norm_(layer.parameters(), 1, error_if_nonfinite=True)
            sums[3] = torch.maximum(sums[3], norm.detach().double())
            opt.step()
            if step % 256 == 0 or step == total or step in (1, 16, 64):
                values = sums.tolist()
                assert all(map(math.isfinite, values))
                delta = perf_counter() - start
                obs = dict(
                    step=step,
                    rate=lr,
                    items=int(values[2]),
                    nll=values[0] / values[2],
                    match=values[1] / values[2],
                    max_gradient=values[3],
                    seconds=delta,
                    allocated=torch.cuda.max_memory_allocated(),
                )
                print(
                    "step",
                    step,
                    "of",
                    total,
                    "nats",
                    round(obs["nll"], 5),
                    "train",
                    round(obs["match"], 5),
                    "seconds",
                    round(delta, 2),
                    "cells/s",
                    round(sites / delta),
                    "peak",
                    obs["allocated"],
                    flush=True,
                )
                if delta > 10800 or obs["allocated"] > 21 * 2**30:
                    raise RuntimeError("Fit exceeded registered budget")
                log.append(obs)
                sums.zero_()
        assert tag.hexdigest() == m["order"]["sha256"]
        actual = m["training"]["train"]
        assert (
            seen == actual["requests"]
            and pieces == actual["language_pieces"]
            and sites == actual["visible_cells"]
        )
        assert net is None or all(p.grad is None for p in net.parameters())
        state = {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()}
        assert all(t.isfinite().all() for t in state.values())
        delta = {k: int((state[k] != v).sum()) for k, v in orig.items()}
        assert sum(delta.values()) > 0 and manifest(data, verified) == m and pins() == checked
        tmp = file.with_suffix(".partial")
        save_file(state, str(tmp))
        restored = load_file(str(tmp))
        assert set(state) == set(restored) and all(torch.equal(v, restored[k]) for k, v in state.items())
        layer.load_state_dict(restored, strict=True)
        cost = resources(start)
        if (
            cost["wall_seconds"] > 10800
            or cost["allocated"] > 21 * 2**30
            or cost["swap"]
            or cost["cgroup_peak"] > 16 * 2**30
        ):
            raise ArithmeticError("Exceeded budget")
        tmp.rename(file)
        result = dict(
            version="visual-interval/1",
            arm=arm,
            language=old,
            bindings=checked,
            material=data,
            verified=verified,
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            seed=material.SEED,
            trainable=weights,
            order=m["order"],
            steps=total,
            requests=seen,
            cells=sites,
            tokens=pieces,
            change=delta,
            cost=cost,
            framework=torch.__version__,
            train_log=log,
        )
        write(path, result)
        print("sealed", arm, sha(path), result["weights"], weights, cost, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
