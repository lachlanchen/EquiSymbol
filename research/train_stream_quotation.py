"""Fit two matched conditional readers for the original glyph stream."""

from __future__ import annotations

import os
import sys
import time
import torch
import numpy as np
from safetensors.torch import load_file
from radial.stream_quotation import LineReader, losses, MODES
from research.train_stream_spot import lr, save
from research.stream_legend import sha, read, write
from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.stream_quotation_data import PUB, PRIVATE, MATRIX, CHARSET, INIT, STEPS, SEED
from research.check_stream_quotation import PROOF, ready

CHOICE = PUB / "choice.json"
PROGRAM = (
    "research/train_stream_quotation.py",
    "research/train_stream_spot.py",
    "research/check_stream_quotation.py",
    "research/stream_runtime.py",
)


def secure(table, claim):
    if not __debug__ or not claim or sha(PROOF) != claim:
        raise ValueError("First check the source records")
    p = read(PROOF)
    a = ready(table)
    assert p["data"] == table and p["code"] == sha("research/check_stream_quotation.py")
    assert all(p["splits"][k]["items"] == n["rows"] for k, n in a["panels"].items())
    return dict(
        data=table,
        audit=claim,
        code={k: sha(k) for k in PROGRAM},
        params=a["params"],
        order=a["panels"],
        initial=a["bindings"][INIT.name],
    )


def release(name):
    if name not in MODES:
        raise ValueError("Unknown condition")
    return PUB / (name + ".json")


def weights(name, i):
    release(name)
    if not 1 <= i <= STEPS:
        raise ValueError("Unknown state")
    return PRIVATE / name / f"epoch{i}.safetensors"


class Bank:
    def __init__(self, split, device):
        self.split = split
        self.device = device
        with np.load(MATRIX / (split + ".npz")) as z:
            self.rows = torch.as_tensor(z["rows"], dtype=torch.long, device=device)
            self.cells = torch.as_tensor(z["cells"].astype(np.int32), device=device)
        profile = np.load(MATRIX / (split + ".npy"), mmap_mode="c")
        self.dist = torch.from_numpy(profile).to(device, non_blocking=False)

    def get(self, batch, h, w, mode):
        a, m, b, n, s, t, c = self.rows.index_select(0, batch).unbind(1)
        i = torch.arange(h, device=self.device)
        j = torch.arange(w, device=self.device)
        pos = torch.minimum(i[None, :], m[:, None] - 1)
        meta = self.dist[c[:, None] + pos]
        p = self.cells[a[:, None] + pos]
        q = self.cells[b[:, None] + torch.minimum(j[None, :], n[:, None] - 1)]
        d = meta[:, :, :2].long()
        z = meta[:, :, 2:].long()
        if mode == "blind":
            z = torch.zeros_like(z)
        return q, p, n, m, d, z, torch.stack((s, t), dim=-1)

    def batches(self, epoch, mode):
        with np.load(MATRIX / (self.split + str(epoch) + ".npz")) as z:
            order = torch.as_tensor(z["order"], device=self.device, dtype=torch.long)
            tasks = z["tasks"].tolist()
        for lo, count, h, w in tasks:
            yield self.get(order[lo : lo + count], h, w, mode)


def pass_through(net, mode, bank, features, e=0, optimizer=None, offset=0, total=0):
    fit = optimizer is not None
    net.train(fit)
    tick = time.perf_counter()
    summary = []
    count = 0
    with torch.set_grad_enabled(fit):
        for j, (q, p, n, m, d, z, label) in enumerate(bank.batches(e, mode), 1):
            if fit:
                for group in optimizer.param_groups:
                    group["lr"] = lr(offset + j, total)
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fit):
                scores = net(features[q], features[p], n, m, d, z)
            x = losses(scores, d, label)
            cost = x.mean()
            if fit:
                cost.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                if not cost.isfinite():
                    raise ValueError("Nonfinite training loss")
                optimizer.step()
            else:
                norm = torch.zeros_like(cost)
            with torch.no_grad():
                first = scores[:, :, 0].argmax(1).eq(label[:, 0])
                summary.append(torch.stack((x.double().sum(), first.sum(), norm)))
                count += len(n)
            if fit and (j == 1 or j % 300 == 0):
                print(e + 1, j, float(cost.detach()), round(time.perf_counter() - tick, 1), flush=True)
    stats = torch.stack(summary)
    if not torch.isfinite(stats).all() or count != len(bank.rows):
        raise ArithmeticError("Incomplete law")
    nll, hits, _ = stats.sum(0).tolist()
    return dict(
        items=count,
        start=int(hits),
        loss=nll / count,
        updates=j if fit else 0,
        peak_grad=float(stats[:, 2].max()),
        seconds=time.perf_counter() - tick,
    )


def fit(mode, data, claim):
    t = time.perf_counter()
    args = secure(data, claim)
    out = release(mode)
    folder = weights(mode, 1).parent
    if folder.exists() or out.exists():
        raise FileExistsError(folder)
    with job(0.74) as gpu:
        if gpu.world != 1:
            raise ValueError("Single device")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        model = LineReader()
        assert sum(p.numel() for p in model.parameters()) == args["params"]
        model.load_state_dict(load_file(INIT), strict=True)
        model.to(gpu.device)
        adam = torch.optim.AdamW(
            model.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        with np.load(CHARSET) as glyphs:
            lookup = torch.tensor(glyphs["visual"], device=gpu.device)
        tr = Bank("fit", gpu.device)
        dev = Bank("dev", gpu.device)
        initial = pass_through(model, mode, dev, lookup)
        print("start", initial, flush=True)
        folder.mkdir()
        rows = []
        first = 0
        total = sum(args["order"]["fit"]["steps"])
        for e in range(STEPS):
            learn = pass_through(model, mode, tr, lookup, e, adam, first, total)
            check = pass_through(model, mode, dev, lookup)
            file = weights(mode, e + 1)
            first += learn["updates"]
            r = dict(
                epoch=e + 1, fit=learn, dev=check, weight=save(model, file), bytes=file.stat().st_size
            )
            write(folder / f"{e+1}.json", r)
            rows.append(r)
            print(mode, first, check, flush=True)
        best = min(rows, key=lambda z: z["dev"]["loss"])
        assert first == total and args == secure(data, claim)
        bill = resources(t)
        assert bill["allocated"] <= 18 * 2**30 and bill["swap"] == 0
        write(
            out,
            dict(
                mode=mode,
                binding=args,
                owner=os.environ["INVOCATION_ID"],
                initial=initial,
                epochs=rows,
                updates=total,
                selected=best["epoch"],
                weight=best["weight"],
                loss=best["dev"]["loss"],
                resources=bill,
            ),
        )
        print("trained", mode, sha(out))


def verify(k, pin):
    f = release(k)
    if not pin or sha(f) != pin:
        raise ValueError("Require external weight and run pin")
    r = read(f)
    assert r["mode"] == k
    for c in r["epochs"]:
        assert c["weight"] == sha(weights(k, c["epoch"]))
    best = min(r["epochs"], key=lambda z: z["dev"]["loss"])
    assert len(r["epochs"]) == STEPS and (best["epoch"], best["weight"], best["dev"]["loss"]) == (
        r["selected"],
        r["weight"],
        r["loss"],
    )
    return r


def choose(blind, match):
    pins = dict(blind=blind, match=match)
    if CHOICE.exists():
        raise FileExistsError(CHOICE)
    left, right = [verify(k, pins[k]) for k in MODES]
    a = left["binding"]
    assert a == right["binding"] == secure(a["data"], a["audit"])
    winner = min((left, right), key=lambda z: z["loss"])
    write(
        CHOICE,
        dict(
            runs=pins,
            selected=winner["mode"],
            binding=a,
            loss={v["mode"]: v["loss"] for v in [left, right]},
        ),
    )
    print("chosen", winner["mode"], sha(CHOICE))


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        choose(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
