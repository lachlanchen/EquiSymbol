"""Two visual title readers, the same optimizer calls and development examples."""

from __future__ import annotations
from pathlib import Path
import gc
import os
from time import perf_counter, process_time
import sys
import numpy as np
import torch
from safetensors.torch import load_file
from research.stream_transfer_books import (
    DIR,
    FIT,
    FOLDER,
    DATA,
    ARMS,
    AUDIT,
    SEED,
    Finder,
    EPOCHS,
    verify,
)
from research.train_stream_boundaries import Samples
from research.train_stream_spot import iterate, save
from research.stream_runtime import job
from research.stream_legend import read, sha, write

CODE = (
    "research/train_stream_question_transfer.py",
    "research/train_stream_boundaries.py",
    "research/train_stream_spot.py",
    "research/stream_spot_data.py",
    "research/stream_runtime.py",
    "research/stream_transfer_books.py",
    "radial/stream_spot.py",
    "research/check_stream_transfer_books.py",
)


class PairBook(Samples):
    def __init__(self, split, arm, device):
        self.split = split
        self.device = device
        blocks = [split, arm] if split == "fit" else [split]
        fields = [[], [], []]
        start = lab = 0
        for block in blocks:
            with np.load(DIR / f"{block}.npz") as raw:
                pieces = [raw[k] for k in ("cells", "row", "valid")]
                cells, rows, labels = pieces
                rows[:, 0] += start
                rows[:, 3] += lab
                start += len(cells)
                lab += len(labels)
                for field, p in zip(fields, pieces, strict=True):
                    field.append(torch.as_tensor(p, device=device, dtype=torch.long))
        self.cells, self.rows, self.valid = (torch.cat(f) if len(f) > 1 else f[0] for f in fields)
        self.k = int(self.rows[:, 4].max())
        assert len(self.cells) == int(self.rows[-1, 0] + self.rows[-1, 1])
        assert len(self.valid) == int(self.rows[-1, 3] + self.rows[-1, 4])

    def batches(self, e):
        with np.load(DIR / f"{self.split}{e}.npz") as data:
            plan = data["shape"].tolist()
            order = torch.as_tensor(data["order"], device=self.device, dtype=torch.long)
        for n, start, size in plan:
            yield self.batch(order[start : start + size], n)


def source():
    return {k: sha(k) for k in CODE}


def path(arm, e):
    if arm not in ARMS or e not in range(1, EPOCHS + 1):
        raise ValueError("Unknown model")
    return FOLDER / arm / f"epoch{e}.safetensors"


def valid(pin):
    if not pin or sha(FIT) != pin or not __debug__:
        raise ValueError("Invalid fit")
    meta = read(FIT)
    assert meta["programs"] == source() and meta["data"] == sha(DATA) and meta["audit"] == sha(AUDIT)
    assert meta["parameters"] == 82882 and list(meta["arms"]) == list(ARMS)
    for name, record in meta["arms"].items():
        assert len(record["epochs"]) == EPOCHS
        for i, r in enumerate(record["epochs"], 1):
            assert r["epoch"] == i and r["weight"] == sha(path(name, i))
        best = min(record["epochs"], key=lambda r: r["validation"]["nats"])
        assert record["selected"] == best["epoch"] and record["weight"] == best["weight"]
    a, b = meta["arms"].values()
    assert a["updates"] == b["updates"] and a["trained"] == b["trained"]
    assert a["initial"]["hits"] == b["initial"]["hits"]
    assert abs(a["initial"]["nats"] - b["initial"]["nats"]) < 1e-7
    return meta


def reader(pin, arm, device="cpu"):
    r = valid(pin)["arms"][arm]
    model = Finder()
    model.load_state_dict(load_file(str(path(arm, r["selected"]))), strict=True)
    return model.to(device).requires_grad_(False).eval()


def train(gpu, arm, schedule):
    t = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    net = Finder()
    net.load_state_dict(load_file(str(DIR / "initial.safetensors")), strict=True)
    net.to(gpu.device)
    with np.load(DIR / "palette.npz") as data:
        glyphs = torch.as_tensor(data["ink"], device=gpu.device)
    monitor = PairBook("dev", arm, gpu.device)
    training = PairBook("fit", arm, gpu.device)
    start = iterate(net, monitor, glyphs, 0)
    print(arm, "initial", start)
    dest = FOLDER / arm
    dest.mkdir()
    n = sum(r["steps"] for r in schedule)
    assert all(len(training.rows) == r["rows"] for r in schedule)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    steps = 0
    epochs = []
    for e in range(EPOCHS):
        update = iterate(net, training, glyphs, e, optimizer=opt, first=steps, total=n)
        steps += update["batches"]
        assert update["batches"] == schedule[e]["steps"]
        dev = iterate(net, monitor, glyphs, 0)
        digest = save(net, path(arm, e + 1))
        rec = dict(epoch=e + 1, update=update, validation=dev, weight=digest)
        write(dest / f"epoch{e+1}.json", rec)
        epochs.append(rec)
        print("saved", arm, e + 1, steps, dev)
        if perf_counter() - t > 7200:
            raise RuntimeError("fit duration")
    best = min(epochs, key=lambda r: r["validation"]["nats"])
    assert steps == n and torch.cuda.max_memory_allocated() < 19 * 2**30
    return dict(
        initial=start,
        epochs=epochs,
        updates=steps,
        trained=len(training.rows) * EPOCHS,
        selected=best["epoch"],
        weight=best["weight"],
        nats=best["validation"]["nats"],
        bytes=path(arm, best["epoch"]).stat().st_size,
        device=gpu.usage(),
        seconds=perf_counter() - t,
    )


def main(data, replay):
    t = perf_counter()
    assert not FOLDER.exists() and not FIT.exists()
    code = source()
    info = verify(data)
    assert sha(AUDIT) == replay and replay
    audit = read(AUDIT)
    assert (
        audit["inputs"] == data and audit["program"] == code["research/check_stream_transfer_books.py"]
    )
    assert audit["scheduled"] == info["scheduled"] and audit["rendered"] == info["palette"]["pixels"]
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    n, d = map(int, (cg / "cpu.max").read_text().split())
    assert (
        n <= 2 * d
        and int((cg / "memory.max").read_text()) <= 16 * 2**30
        and not int((cg / "memory.swap.max").read_text())
    )
    with job(0.72) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        assert info["params"] == sum(p.numel() for p in Finder().parameters()) == 82882
        FOLDER.mkdir()
        runs = {}
        for arm in ARMS:
            runs[arm] = train(gpu, arm, info["scheduled"]["fit"])
            gc.collect()
            torch.cuda.empty_cache()
            assert sha(DATA) == data and sha(AUDIT) == replay and code == source()
            print(arm, "selected", runs[arm]["selected"], runs[arm]["weight"])
        assert verify(data) == info
        write(
            FIT,
            dict(
                programs=code,
                data=data,
                audit=replay,
                parameters=82882,
                initial=info["initial"],
                seed=SEED,
                arms=runs,
                seconds=perf_counter() - t,
                cpu=process_time(),
                memory=int((cg / "memory.peak").read_text()),
                swap=int((cg / "memory.swap.peak").read_text()),
                invocation=os.environ["INVOCATION_ID"],
            ),
        )
        valid(sha(FIT))
        print("closed", sha(FIT))


if __name__ == "__main__":
    main(*sys.argv[1:])
