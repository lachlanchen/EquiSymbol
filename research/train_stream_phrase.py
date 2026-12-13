"""Same initialization, optimizer, loss, selection rule and model as the first ink trial."""

from __future__ import annotations
import sys
import time
import os
import resource
import torch
import numpy as np
from safetensors.torch import load_file
from research.stream_runtime import job
from research.stream_phrase_data import (
    DIR,
    DATA,
    TRAIN,
    Finder,
    HOME,
    SEED,
    PUB,
    verify,
    EPOCHS,
    sha,
    write,
    read,
)
from research.train_stream_spot import Bank, iterate, save
from research.check_stream_phrase_data import AUDIT

FIT = PUB / "ink.json"
FOLDER = HOME / "ink"


class Local(Bank):
    def __init__(self, label, gpu):
        self.device = gpu
        self.split = label
        with np.load(DIR / (label + ".npz")) as r:
            self.cells, self.rows, self.valid = (
                torch.tensor(r[k], device=gpu, dtype=torch.long) for k in ("cells", "row", "valid")
            )
            self.k = int(r["row"][:, -1].max())

    def batches(self, e):
        with np.load(DIR / f"{self.split}{e}.npz") as r:
            order = torch.tensor(r["order"], device=self.device, dtype=torch.long)
            schedule = r["shape"].tolist()
        for width, start, n in schedule:
            yield self.batch(order[start : start + n], width)


def check(data, review):
    r = verify(data)
    if not __debug__ or not review or sha(AUDIT) != review:
        raise ValueError("Missing external review")
    x = read(AUDIT)
    assert (
        x["program"] == sha("research/check_stream_phrase_data.py")
        and x["data"] == data
        and x["digest"] == r["palette"]["pixels"]
    )
    assert all(r["scheduled"][s]["applications"] == x["split"][s]["steps"] for s in TRAIN)
    return r


def fixed(n):
    return FOLDER / f"epoch{n}.safetensors"


def valid(pin):
    if not pin or sha(FIT) != pin:
        raise ValueError("Unverified result")
    r = read(FIT)
    assert (
        __debug__
        and r["program"] == sha(__file__)
        and r["data"] == sha(DATA)
        and r["replay"] == sha(AUDIT)
    )
    assert r["mode"] == "ink" and len(r["epochs"]) == EPOCHS
    assert all(
        i == row["epoch"] and sha(fixed(i)) == row["weight"] for i, row in enumerate(r["epochs"], 1)
    )
    v = min(r["epochs"], key=lambda q: q["validation"]["nats"])
    assert (v["epoch"], v["weight"], v["validation"]["nats"]) == (r["selected"], r["weight"], r["nats"])
    return r


def main(data, review):
    start = time.perf_counter()
    pin = sha(__file__)
    r = check(data, review)
    assert not FIT.exists()
    with job(fraction=0.63) as run:
        assert run.world == 1
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        net = Finder()
        assert sum(p.numel() for p in net.parameters()) == r["params"] == 82882
        net.load_state_dict(load_file(DIR / "initial.safetensors"))
        net.to(run.device)
        with np.load(DIR / "palette.npz") as assets:
            plane = torch.tensor(assets["ink"], device=run.device)
        fit, dev = (Local(k, run.device) for k in TRAIN)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        total = sum(r["scheduled"]["fit"]["applications"])
        FOLDER.mkdir(exist_ok=False)
        before = iterate(net, dev, plane, 0)
        steps = 0
        records = []
        print("initial", before, flush=True)
        for e in range(EPOCHS):
            fit_info = iterate(net, fit, plane, e, optimizer=optimizer, first=steps, total=total)
            steps += fit_info["batches"]
            info = iterate(net, dev, plane, 0)
            row = dict(epoch=e + 1, update=fit_info, validation=info, weight=save(net, fixed(e + 1)))
            write(FOLDER / f"{e+1}.json", row)
            records.append(row)
            print(e + 1, steps, info, flush=True)
        assert pin == sha(__file__) and data == sha(DATA) and total == steps
        best = min(records, key=lambda x: x["validation"]["nats"])
        write(
            FIT,
            dict(
                program=pin,
                data=data,
                replay=review,
                mode="ink",
                initial=before,
                epochs=records,
                params=r["params"],
                updates=steps,
                trained=EPOCHS * len(fit.rows),
                selected=best["epoch"],
                nats=best["validation"]["nats"],
                weight=best["weight"],
                bytes=fixed(best["epoch"]).stat().st_size,
                device=run.usage(),
                host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=time.perf_counter() - start,
                cpu=time.process_time(),
                invocation=os.environ["INVOCATION_ID"],
            ),
        )
        valid(sha(FIT))
        print("sealed", sha(FIT), best["epoch"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
