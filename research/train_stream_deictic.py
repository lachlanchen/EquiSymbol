"""Matched three-pass scoped retraining of a visual question reader."""

from __future__ import annotations

import gc
from pathlib import Path
from math import ceil, cos, pi
import os
import sys
from time import perf_counter, process_time
import numpy as np
import torch
from safetensors.torch import load_file

from radial.stream_deictic import Reader, Pointer, relation, SOFT
from radial.stream_spot import objective
from research.train_stream_spot import save
from research.stream_runtime import job
from research.stream_referent_pairs import DATA, EXTRA, EPOCHS, DEST, PUB, HOME, SEED_ORDER, check
from research.check_stream_referent_pairs import AUDIT, CODE
from research.stream_legend import read, sha, write

FIT = PUB / "fit.json"
DIR = HOME / "fit"
ARMS = ("independent", "paired")
FILES = (
    "research/train_stream_deictic.py",
    "radial/stream_deictic.py",
    "research/check_stream_referent_pairs.py",
    "research/check_stream_spot_data.py",
    "research/stream_runtime.py",
    "radial/stream_spot.py",
    "research/train_stream_spot.py",
)


def setup(data, audit):
    if not __debug__ or not data or not audit or sha(EXTRA) != data or sha(AUDIT) != audit:
        raise ValueError("Missing source authentication")
    r = read(AUDIT)
    assert r["interventions"] == data and r["helpers"] == sha(CODE)
    assert (
        r["implementation"] == sha(FILES[2])
        and r["alphabet"]["distinct_joint"] == r["alphabet"]["cells"]
    )
    return dict(data=data, audit=audit, code={p: sha(p) for p in FILES})


def rate(t, total):
    warm = ceil(total * 0.04)
    if t <= warm:
        return 1.0e-3 * t / warm
    return 1.0e-3 * (0.05 + 0.475 * (1 + cos(pi * (t - warm) / (total - warm))))


def order_for_arm(indices, offset, choices):
    local = indices - offset
    return offset + (local // 4) * 4 + choices[local]


class Pages:
    def __init__(self, side, device):
        self.side = side
        self.device = device
        bags = [DEST / (side + ".npz")]
        if side == "fit":
            bags.append(DEST / "supplement.npz")
        bags.append(DATA / (side + ".npz"))
        buckets = [[], [], []]
        start = index = self.prefix = 0
        for f in bags:
            with np.load(f) as rec:
                cells, rows, labels = [rec[k] for k in ("cells", "row", "valid")]
                rows[:, 0] += start
                rows[:, 3] += index
                for group, x in zip(buckets, (cells, rows, labels), strict=True):
                    group.append(torch.as_tensor(x, device=device, dtype=torch.long))
                start += len(cells)
                index += len(labels)
                if "other" in rec:
                    self.choices = torch.as_tensor(
                        rec["choices"].reshape(-1), device=device, dtype=torch.long
                    )
                    self.other = torch.as_tensor(rec["other"], device=device, dtype=torch.long)
                else:
                    self.prefix += len(rows)
        self.cells, self.rows, self.labels = (torch.cat(parts) for parts in buckets)
        assert self.prefix + len(self.choices) == len(self.rows)
        self.k = int(self.rows[:, 4].max())
        self.span = torch.arange(self.k, device=device)
        self.indices = torch.arange(256, device=device)

    def read(self, i, n, paired):
        offset, length, split, base, count = self.rows.index_select(0, i).unbind(1)
        indices = offset[:, None] + self.indices[:n]
        cells = self.cells[indices.clamp_max(self.cells.numel() - 1)]
        label = self.span[: 1 if paired else self.k][None, :]
        answers = self.labels[(base[:, None] + label).clamp_max(len(self.labels) - 1)]
        return cells, split, length, answers.masked_fill((label >= count[:, None])[:, :, None], -1)

    def tasks(self, epoch, arm):
        with np.load(DATA / f"{self.side}{epoch}.npz") as file:
            shape = file["shape"].tolist()
            order = torch.as_tensor(file["order"], device=self.device, dtype=torch.long)
        for n, loc, length, paired in shape:
            index = order[loc : loc + length]
            distractor = None
            if paired and self.side == "fit":
                if arm == "independent":
                    index = order_for_arm(index, self.prefix, self.choices)
                elif arm == "paired":
                    distractor = self.other[index - self.prefix]
                else:
                    raise ValueError(arm)
            yield (*self.read(index, n, paired), distractor)


def run(net, arm, bank, plane, e, optimizer=None, step=0, total=0):
    learning = optimizer is not None
    net.train(learning)
    torch.cuda.synchronize()
    t = perf_counter()
    reports = []
    examples = role_count = 0
    with torch.set_grad_enabled(learning):
        for j, (cells, q, n, answers, other) in enumerate(bank.tasks(e, arm), 1):
            if learning:
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = rate(j + step, total)
            with torch.autocast("cuda", enabled=learning, dtype=torch.bfloat16):
                scores = net(plane[cells], q, n)
            # Validation selection uses the same marginal NLL in both models.
            likelihood = objective(scores, answers)[0]
            extra = scores.new_zeros(())
            if other is not None:
                extra = relation(scores, answers[:, 0], other).sum()
                role_count += len(cells)
            loss = (likelihood.sum() + SOFT * extra) / len(cells)
            if learning:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
            else:
                norm = torch.zeros_like(loss)
            examples += len(cells)
            reports.append(
                torch.stack([likelihood.detach().double().sum(), extra.detach(), norm.detach()])
            )
            if j % 1000 == 0:
                print(
                    arm,
                    e + 1,
                    j,
                    round(float(loss.detach()), 5),
                    round(perf_counter() - t, 2),
                    flush=True,
                )
    values = torch.stack(reports)
    assert bool(torch.isfinite(values).all()) and examples == len(bank.rows)
    return dict(
        rows=examples,
        steps=j,
        nats=float(values[:, 0].sum()) / examples,
        role_terms=role_count,
        relative=float(values[:, 1].sum()) / max(role_count, 1),
        gradient=float(values[:, 2].max()),
        seconds=perf_counter() - t,
    )


def snap(arm, n):
    if arm not in ARMS or n not in range(1, EPOCHS + 1):
        raise ValueError((arm, n))
    return DIR / arm / f"pass{n}.safetensors"


def train(gpu, initial, arm, train, dev, plane, timetable):
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED_ORDER)
    net = Reader()
    net.load_state_dict(load_file(str(initial)), strict=True)
    net.to(gpu.device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=1e-3, betas=(0.9, 0.96), weight_decay=0.02, fused=True
    )
    n = sum(x["steps"] for x in timetable)
    parent = run(net, arm, dev, plane, 0)
    print("start", arm, parent, flush=True)
    steps = 0
    records = []
    (DIR / arm).mkdir()
    for e, schedule in enumerate(timetable):
        stats = run(net, arm, train, plane, e, optimizer, steps, n)
        assert stats["steps"] == schedule["steps"] and stats["rows"] == schedule["rows"]
        assert stats["role_terms"] == (len(train.other) if arm == "paired" else 0)
        steps += stats["steps"]
        test = run(net, arm, dev, plane, 0)
        assert test["role_terms"] == 0
        release = snap(arm, e + 1)
        dig = save(net, release)
        row = dict(
            epoch=e + 1, training=stats, validation=test, weight=dig, bytes=release.stat().st_size
        )
        write(release.with_suffix(".json"), row)
        records.append(row)
        print("saved", arm, e + 1, steps, dig, test, flush=True)
        if perf_counter() - start > 7200:
            raise RuntimeError("Fit time ceiling")
    best = min(records, key=lambda r: r["validation"]["nats"])
    assert n == steps and torch.cuda.max_memory_allocated() < 20 * 2**30
    return dict(
        initial=parent,
        epochs=records,
        updates=steps,
        examples=len(train.rows) * EPOCHS,
        selected=best["epoch"],
        weight=best["weight"],
        seconds=perf_counter() - start,
        devices=gpu.usage(),
    )


def verify(pin):
    if not __debug__ or not pin or sha(FIT) != pin:
        raise ValueError("Missing weight pin")
    r = read(FIT)
    assert setup(r["inputs"]["data"], r["inputs"]["audit"]) == r["inputs"]
    assert r["initial"] == sha(DIR / "initial.safetensors")
    assert r["parameters"] == sum(t.numel() for t in Reader().parameters()) <= 500000
    assert tuple(r["arms"]) == ARMS and r["seed"] == SEED_ORDER and r["swap"] == 0
    for name, arm in r["arms"].items():
        assert len(arm["epochs"]) == EPOCHS
        assert sum(s["training"]["steps"] for s in arm["epochs"]) == arm["updates"]
        assert sum(s["training"]["rows"] for s in arm["epochs"]) == arm["examples"]
        for e, x in enumerate(arm["epochs"], 1):
            assert e == x["epoch"] and sha(snap(name, e)) == x["weight"]
        winner = min(arm["epochs"], key=lambda p: p["validation"]["nats"])
        assert winner["epoch"] == arm["selected"] and winner["weight"] == arm["weight"]
    a, b = r["arms"].values()
    assert a["updates"] == b["updates"] and a["examples"] == b["examples"]
    assert abs(a["initial"]["nats"] - b["initial"]["nats"]) < 1e-6
    return r


def load(pin, arm, device="cpu"):
    r = verify(pin)["arms"][arm]
    return Pointer.load(snap(arm, r["selected"]), r["weight"], device)


def main(data, audit):
    start = perf_counter()
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    q, d = map(int, (cg / "cpu.max").read_text().split())
    assert not FIT.exists() and not DIR.exists() and q <= d * 2
    assert int((cg / "memory.max").read_text()) <= 16 * 2**30 and not int(
        (cg / "memory.swap.max").read_text()
    )
    bound = setup(data, audit)
    meta = check(data)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    with job(0.77) as gpu:
        assert gpu.world == 1 and "4090" in torch.cuda.get_device_name()
        torch.manual_seed(SEED_ORDER)
        net = Reader()
        count = sum(x.numel() for x in net.parameters())
        assert 0 < count <= 500000
        DIR.mkdir()
        initial = DIR / "initial.safetensors"
        digest = save(net, initial)
        train_set, dev = [Pages(side, gpu.device) for side in ("fit", "dev")]
        plane = torch.as_tensor(np.load(DATA / "plane.npy"), device=gpu.device)
        torch.cuda.empty_cache()
        logs = {}
        for arm in ARMS:
            logs[arm] = train(gpu, initial, arm, train_set, dev, plane, meta["schedule"]["fit"])
            gc.collect()
            torch.cuda.empty_cache()
            assert bound == setup(data, audit)
            print("selection", arm, logs[arm]["selected"], logs[arm]["weight"], flush=True)
        assert check(data) == meta
        write(
            FIT,
            dict(
                inputs=bound,
                initial=digest,
                seed=SEED_ORDER,
                parameters=count,
                arms=logs,
                seconds=perf_counter() - start,
                cpu=process_time(),
                memory=int((cg / "memory.peak").read_text()),
                swap=int((cg / "memory.swap.peak").read_text()),
                invocation=os.environ["INVOCATION_ID"],
            ),
        )
        verify(sha(FIT))
        print("closed", sha(FIT))


if __name__ == "__main__":
    main(*sys.argv[1:])
