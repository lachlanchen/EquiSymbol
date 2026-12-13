"""Matched, single-GPU boundary training on the signed visual streams."""

from __future__ import annotations
import sys
import time
import os
import resource
import math
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from research.stream_spot_data import verify, DATA, DIR, PUB, HOME, SEED, EPOCHS, TRAIN
from research.check_stream_spot_data import OUTPUT
from research.stream_runtime import job
from research.stream_legend import read, write, sha
from radial.stream_spot import INPUTS, Finder, objective

CORPUS = "7a8833ffcaccef77fdd0aa64dcc4a2c35affafa92c6078f83656c8f73165e563"
AUDIT = "7d3fbe5048baa6228bfa8429ca653e9c2e71fc46c74f9b2dcb664355f20e59dc"
CHOICE = PUB / "choice.json"


def saved(k):
    if k not in INPUTS:
        raise KeyError(k)
    return PUB / (k + ".json")


def fixed(k, e):
    saved(k)
    return HOME / k / ("epoch" + str(e) + ".safetensors")


def check(data, review):
    if (data, review) != (CORPUS, AUDIT) or sha(OUTPUT) != review:
        raise ValueError("Mismatched training selection")
    r = read(OUTPUT)
    s = verify(data)
    if (
        r["data"] != data
        or r["program"] != sha("research/check_stream_spot_data.py")
        or r["pixel_set"] != s["palette"]["pixels"]
    ):
        raise ValueError("Unverified inputs")
    return s


def lr(step, total):
    warm = math.ceil(0.05 * total)
    return (
        0.0015 * step / warm
        if step <= warm
        else 0.00015 + 0.000675 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
    )


class Bank:
    def __init__(self, split, device):
        self.split = split
        self.device = device
        with np.load(DIR / (split + ".npz")) as d:
            self.cells = torch.as_tensor(d["cells"], device=device, dtype=torch.long)
            self.rows = torch.as_tensor(d["row"], device=device, dtype=torch.long)
            self.valid = torch.as_tensor(d["valid"], device=device, dtype=torch.long)
            self.k = int(np.max(d["row"][:, 4]))

    def batch(self, indices, n):
        offset, length, q, at, count = self.rows.index_select(0, indices).unbind(1)
        i = offset[:, None] + torch.arange(n, device=self.device)
        seq = self.cells[i.clamp_max(self.cells.numel() - 1)]
        t = torch.arange(self.k, device=self.device)[None, :]
        labels = self.valid[(at[:, None] + t).clamp_max(len(self.valid) - 1)]
        return seq, q, length, labels.masked_fill((t >= count[:, None])[:, :, None], -1)

    def batches(self, e):
        with np.load(DIR / (self.split + str(e) + ".npz")) as r:
            order = torch.as_tensor(r["order"], device=self.device, dtype=torch.long)
            tasks = r["shape"].tolist()
        for n, j, c in tasks:
            yield self.batch(order[j : j + c], n)


def iterate(net, bank, plane, epoch, *, optimizer=None, first=0, total=0):
    learn = optimizer is not None
    net.train(learn)
    chunks = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    count = 0
    with torch.set_grad_enabled(learn):
        for step, (sequence, q, total_cells, target) in enumerate(bank.batches(epoch), 1):
            if learn:
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = lr(first + step, total)
            with torch.autocast("cuda", enabled=learn, dtype=torch.bfloat16):
                scores = net(plane[sequence], q, total_cells)
            losses, correct = objective(scores, target)
            cost = losses.mean()
            if learn:
                cost.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                if not cost.isfinite():
                    raise FloatingPointError("Nonfinite span loss")
                optimizer.step()
            else:
                norm = torch.zeros_like(cost)
            chunks.append(torch.stack([losses.detach().double().sum(), correct.sum(), norm.detach()]))
            count += len(q)
            if learn and step % 500 == 0:
                print(
                    epoch + 1,
                    step,
                    float(cost.detach()),
                    round(time.perf_counter() - start, 3),
                    flush=True,
                )
    stats = torch.stack(chunks)
    loss, hits, grad = stats.sum(0).tolist()
    if not torch.isfinite(stats).all() or count != len(bank.rows):
        raise ArithmeticError("Incomplete assessment")
    return dict(
        rows=count,
        batches=step,
        nats=loss / count,
        hits=int(hits),
        acc=hits / count,
        peak_grad=float(stats[:, 2].max()),
        seconds=time.perf_counter() - start,
    )


def save(net, path):
    tmp = path.with_suffix(".tmp")
    save_file({k: t.detach().contiguous().cpu() for k, t in net.state_dict().items()}, tmp)
    os.replace(tmp, path)
    return sha(path)


def train(mode, data, audit):
    start = time.perf_counter()
    target = saved(mode)
    if target.exists():
        raise FileExistsError(target)
    pin = sha(__file__)
    r = check(data, audit)
    with job(fraction=0.63) as run:
        if run.world != 1:
            raise ValueError("One GPU")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        net = Finder()
        if sum(p.numel() for p in net.parameters()) != r["params"]:
            raise ValueError("Wrong architecture")
        net.load_state_dict(load_file(DIR / "initial.safetensors"), strict=True)
        net.to(run.device)
        with np.load(DIR / "palette.npz") as chart:
            table = torch.tensor(chart[mode], device=run.device)
        tr, dev = (Bank(k, run.device) for k in TRAIN)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        steps = sum(r["scheduled"]["fit"]["applications"])
        folder = fixed(mode, 1).parent
        folder.mkdir(exist_ok=False, parents=True)
        before = iterate(net, dev, table, 0)
        rows = []
        n = 0
        print("initial", before, flush=True)
        for e in range(EPOCHS):
            update = iterate(net, tr, table, e, optimizer=optimizer, first=n, total=steps)
            n += update["batches"]
            measurement = iterate(net, dev, table, 0)
            digest = save(net, fixed(mode, e + 1))
            rows.append(dict(epoch=e + 1, update=update, validation=measurement, weight=digest))
            write(folder / (str(e + 1) + ".json"), rows[-1])
            print(mode, n, measurement, flush=True)
        assert n == steps and sha(__file__) == pin and sha(DATA) == data
        chosen = min(rows, key=lambda t: t["validation"]["nats"])
        write(
            target,
            dict(
                program=pin,
                data=data,
                replay=audit,
                mode=mode,
                initial=before,
                epochs=rows,
                params=r["params"],
                updates=n,
                trained=EPOCHS * len(tr.rows),
                selected=chosen["epoch"],
                nats=chosen["validation"]["nats"],
                weight=chosen["weight"],
                bytes=fixed(mode, chosen["epoch"]).stat().st_size,
                device=run.usage(),
                host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=time.perf_counter() - start,
                cpu=time.process_time(),
                invocation=os.environ.get("INVOCATION_ID"),
            ),
        )
        print("sealed", mode, sha(target), flush=True)


def valid(mode, pin):
    path = saved(mode)
    if not __debug__ or sha(path) != pin:
        raise ValueError("Changed weights")
    result = read(path)
    assert (
        result["program"] == sha(__file__)
        and result["mode"] == mode
        and result["data"] == CORPUS
        and result["replay"] == AUDIT
    )
    assert len(result["epochs"]) == EPOCHS
    for k, item in enumerate(result["epochs"], 1):
        assert k == item["epoch"] and sha(fixed(mode, k)) == item["weight"]
    w = min(result["epochs"], key=lambda t: t["validation"]["nats"])
    assert (w["epoch"], w["validation"]["nats"], w["weight"]) == (
        result["selected"],
        result["nats"],
        result["weight"],
    )
    return result


def choose(ink, code):
    check(CORPUS, AUDIT)
    assert not CHOICE.exists()
    pins = dict(ink=ink, code=code)
    vals = {k: valid(k, v) for k, v in pins.items()}
    assert (
        vals["ink"]["trained"] == vals["code"]["trained"]
        and vals["ink"]["updates"] == vals["code"]["updates"]
    )
    selected = min(INPUTS, key=lambda k: vals[k]["nats"])
    write(
        CHOICE,
        dict(
            data=CORPUS,
            code_sha=sha(__file__),
            fits=pins,
            loss={k: b["nats"] for k, b in vals.items()},
            selected=selected,
        ),
    )
    print(sha(CHOICE), selected)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        choose(*sys.argv[2:])
    else:
        train(*sys.argv[1:])
