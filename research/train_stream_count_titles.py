"""Fit the original selector plus a four-scalar optical increment on the same data."""

from __future__ import annotations

from time import perf_counter
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from research import reserve_stream_ink_titles as panel
from research import count_stream_ink_positions as data
from research import train_stream_question_transfer as earlier
from research.stream_foreign_features import resources
from research.stream_legend import read, sha, write
from research.train_stream_corpus import energy

FIT = data.PUB / "fit.json"


def binding(pin, source):
    document = data.verify(pin)
    panel.public(source)
    assert read(panel.DOC)["counters"] == pin and pin and source
    return dict(
        census=pin,
        panel=source,
        counts=document["files"]["counts.bin"],
        control=data.BASE,
        plan=data.reader.PLAN,
        implementation=sha(__file__),
        old_code=earlier.source(),
    )


def authenticate(pin):
    if not pin or sha(FIT) != pin or not __debug__:
        raise ValueError("Need authenticated fit")
    doc = read(FIT)
    assert all(doc[k] == v for k, v in binding(doc["census"], doc["panel"]).items())
    assert len(doc["epochs"]) == 4
    for j, r in enumerate(doc["epochs"], 1):
        assert r["epoch"] == j and r["weight"] == sha(data.HOME / f"epoch{j}.safetensors")
    best = min(doc["epochs"], key=lambda v: v["validation"]["nats"])
    assert best["epoch"] == doc["selected"] and best["weight"] == doc["weight"]
    return doc


class Index(earlier.PairBook):
    """Attach each cell's own out-of-fold observation in the same gather."""

    def __init__(self, split, device, width):
        super().__init__(split, "student", device)
        if split == "fit":
            blocks = []
            for key in ("fit", "student"):
                with np.load(data.HOME / (key + ".npz")) as f:
                    blocks.append(torch.from_numpy(f["fold"].astype(np.int64)))
            self.fold = torch.cat(blocks).to(device)
        else:
            self.fold = torch.full((len(self.rows),), data.FOLDS, dtype=torch.long, device=device)
        assert len(self.fold) == len(self.rows)
        self.width = width

    def batch(self, indices, n):
        seq, q, total, valid = super().batch(indices, n)
        return seq + self.fold.index_select(0, indices)[:, None] * self.width, q, total, valid


def observation(device):
    with np.load(earlier.DIR / "palette.npz") as f:
        ink = f["ink"]
    with np.load(data.HOME / "features.npz") as f:
        observed = f["features"]
    assert observed.shape == (data.FOLDS + 1, len(ink), 4)
    v = torch.as_tensor(ink, device=device)
    side = torch.as_tensor(observed, device=device)
    return torch.cat((v[None].expand(len(side), -1, -1), side), -1).flatten(0, 1), len(ink)


def train(gpu, schedule):
    t = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(earlier.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    initial = load_file(str(earlier.DIR / "initial.safetensors"))
    net = data.reader.Finder(initial).to(gpu.device)
    parameters = sum(p.numel() for p in net.parameters())
    assert parameters == 83138
    original = earlier.Finder()
    original.load_state_dict(initial, strict=True)
    original.to(gpu.device)
    plane, columns = observation(gpu.device)
    raw = plane[:columns, :256].contiguous()
    monitor = Index("dev", gpu.device, columns)
    teaching = Index("fit", gpu.device, columns)
    with torch.no_grad():
        seq, q, total, answers = next(teaching.batches(0))
        for amp in (False, True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                new = net(plane[seq], q, total)
                old = original(raw[seq % columns], q, total)
                if not torch.equal(new, old):
                    raise ArithmeticError("Altered initial scores")
    start = earlier.iterate(net, monitor, plane, 0)
    reference = read(earlier.FIT)["arms"]["student"]["initial"]
    assert start["hits"] == reference["hits"] and abs(start["nats"] - reference["nats"]) < 1e-7
    print("initial", start, flush=True)
    n = sum(r["steps"] for r in schedule)
    assert all(len(teaching.rows) == r["rows"] for r in schedule)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0015, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    steps = 0
    epochs = []
    for e in range(earlier.EPOCHS):
        fit = earlier.iterate(net, teaching, plane, e, optimizer=opt, first=steps, total=n)
        assert fit["batches"] == schedule[e]["steps"]
        steps += fit["batches"]
        dev = earlier.iterate(net, monitor, plane, 0)
        path = data.HOME / f"epoch{e+1}.safetensors"
        if path.exists():
            raise FileExistsError(path)
        weight = earlier.save(net, path)
        epochs.append(
            dict(epoch=e + 1, update=fit, validation=dev, weight=weight, bytes=path.stat().st_size)
        )
        print(e + 1, steps, dev, flush=True)
        assert perf_counter() - t < 7200
    selected = min(epochs, key=lambda state: state["validation"]["nats"])
    assert steps == n == 57928 and torch.cuda.max_memory_allocated() < 19 * 2**30
    return dict(
        parameters=parameters,
        initial=start,
        epochs=epochs,
        updates=steps,
        presentations=len(teaching.rows) * earlier.EPOCHS,
        selected=selected["epoch"],
        weight=selected["weight"],
        bytes=selected["bytes"],
        train_seconds=perf_counter() - t,
    )


def admission():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (cg / "cpu.max").read_text().split())
    if (
        quota > 2 * period
        or int((cg / "memory.max").read_text()) > 14 * 2**30
        or int((cg / "memory.swap.max").read_text())
    ):
        raise ValueError("Need two CPU cores, 14 GiB RAM or less, and zero swap")


def main(pin, source):
    t = perf_counter()
    admission()
    if FIT.exists() or list(data.HOME.glob("epoch*.safetensors")):
        raise FileExistsError("Retain the signed fit")
    config = binding(pin, source)
    info = read(earlier.DATA)
    with earlier.job(0.72) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        start = energy(gpu.gpus)
        model = train(gpu, info["scheduled"]["fit"])
        finish = energy(gpu.gpus)
        assert binding(pin, source) == config
        cost = resources(t)
        assert cost["wall_seconds"] < 7200 and not cost["swap"]
        write(FIT, dict(**config, **model, cost=cost, energy_mJ=[start, finish]))
        print(sha(FIT), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
