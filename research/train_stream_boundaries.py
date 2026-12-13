"""Preserve the 82,882-parameter baseline and exact optimiser schedule."""

from __future__ import annotations
from time import perf_counter, process_time
import os
import sys
import resource
import numpy as np
import torch
from safetensors.torch import load_file
from research.train_stream_spot import Bank, iterate, save
from research.stream_runtime import job
from research.stream_boundary_data import (
    verify,
    DIR,
    DATA,
    FIT,
    AUDIT,
    FOLDER,
    SEED,
    TRAIN,
    EPOCHS,
    sha,
    write,
    read,
    Finder,
)


class Samples(Bank):
    def __init__(self, name, device):
        self.split = name
        self.device = device
        with np.load(DIR / f"{name}.npz") as data:
            self.cells, self.rows, self.valid = (
                torch.as_tensor(data[q], dtype=torch.long, device=device)
                for q in ("cells", "row", "valid")
            )
        self.k = int(self.rows[:, 4].max())

    def batches(self, e):
        with np.load(DIR / f"{self.split}{e}.npz") as data:
            plan = data["shape"].tolist()
            order = torch.as_tensor(data["order"], device=self.device, dtype=torch.long)
        for width, i, n in plan:
            yield self.batch(order[i : i + n], width)


def check(data, assessment):
    record = verify(data)
    assert assessment and sha(AUDIT) == assessment
    audit = read(AUDIT)
    assert audit["program"] == sha("research/check_stream_boundaries.py") and audit["inputs"] == data
    assert audit["digest"] == record["palette"]["pixels"]
    for split in TRAIN:
        assert audit["split"][split]["steps"] == record["scheduled"][split]["applications"]
    return record


def path(i):
    return FOLDER / f"epoch{i}.safetensors"


def valid(pin):
    assert __debug__ and pin and sha(FIT) == pin
    x = read(FIT)
    assert x["program"] == sha(__file__) and x["data"] == sha(DATA) and x["replay"] == sha(AUDIT)
    assert x["mode"] == "ink" and x["params"] == 82882 and len(x["epochs"]) == EPOCHS
    for n, entry in enumerate(x["epochs"], 1):
        assert entry["epoch"] == n and entry["weight"] == sha(path(n))
    best = min(x["epochs"], key=lambda r: r["validation"]["nats"])
    assert (
        x["selected"] == best["epoch"]
        and x["nats"] == best["validation"]["nats"]
        and x["weight"] == best["weight"]
    )
    return x


def main(data, assessment):
    start = perf_counter()
    model_file = sha(__file__)
    r = check(data, assessment)
    assert not FOLDER.exists() and not FIT.exists()
    n_update = sum(r["scheduled"]["fit"]["applications"])
    with job(0.65) as gpu:
        assert gpu.world == 1
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        net = Finder()
        net.load_state_dict(load_file(str(DIR / "initial.safetensors")), strict=True)
        net.to(gpu.device)
        params = sum(p.numel() for p in net.parameters())
        assert params == r["params"] == 82882
        with np.load(DIR / "palette.npz") as data0:
            view = torch.tensor(data0["ink"], device=gpu.device)
        training, monitor = (Samples(label, gpu.device) for label in TRAIN)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        FOLDER.mkdir()
        base = iterate(net, monitor, view, 0)
        print("before", base, flush=True)
        steps = 0
        epochs = []
        for e in range(EPOCHS):
            update = iterate(net, training, view, e, optimizer=opt, first=steps, total=n_update)
            steps += update["batches"]
            dev = iterate(net, monitor, view, 0)
            digest = save(net, path(e + 1))
            epoch = dict(epoch=e + 1, update=update, validation=dev, weight=digest)
            write(FOLDER / f"{e+1}.json", epoch)
            epochs.append(epoch)
            print("released", e + 1, steps, dev, flush=True)
        assert (
            steps == n_update
            and sha(__file__) == model_file
            and sha(AUDIT) == assessment
            and sha(DATA) == data
        )
        winner = min(epochs, key=lambda entry: entry["validation"]["nats"])
        write(
            FIT,
            dict(
                program=model_file,
                data=data,
                replay=assessment,
                mode="ink",
                params=params,
                initial=base,
                epochs=epochs,
                updates=steps,
                trained=len(training.rows) * EPOCHS,
                selected=winner["epoch"],
                nats=winner["validation"]["nats"],
                weight=winner["weight"],
                bytes=path(winner["epoch"]).stat().st_size,
                device=gpu.usage(),
                seconds=perf_counter() - start,
                cpu=process_time(),
                host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                invocation=os.environ["INVOCATION_ID"],
            ),
        )
        valid(sha(FIT))
        print("done", sha(FIT), winner["epoch"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
