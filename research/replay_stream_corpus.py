"""Recompute the folded LM losses on the original held development windows."""

from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.torch import load_file
import torch

from radial.stream_language import LanguageConfig, StreamLM
from research.stream_legend import read, sha, write
from research.stream_mixture import STORE, SOURCES, BASE, PUBLIC

PATH = PUBLIC / "result.json"
PLAN = "122c2ac7e3476c0b36f5dcf9d138c15560a8684b8f9c21bb6670762646bfa52e"
OLD = 57344
B, L, STEPS = 128, 1024, 90112


def samples(name, i, actual):
    original = np.memmap(STORE / name / "dev.u16", dtype="<i2", mode="r")
    n = (len(original) - 1) // L
    # Derive the original random order without using the trainer's iterator.
    order = np.arange(n)
    np.random.Generator(np.random.PCG64(166661 + 123 + i)).shuffle(order)
    starts = order[: min(32, n)] * L
    source = np.stack([original[k : k + L + 1] for k in starts])
    if (
        actual["starts"] != starts.tolist()
        or actual["targets"] != len(source) * L
        or actual["sha"] != hashlib.sha256(source.tobytes()).hexdigest()
    ):
        raise ValueError("dev source mismatch " + name)
    return torch.from_numpy(source.astype("i8"))


def check(pin):
    if not pin or sha(PATH) != pin or sha(PUBLIC / "replay.md") != PLAN:
        raise ValueError("wrong terminal experiment")
    h = read(PATH)
    initial = read(PUBLIC / "initial.json")
    assert initial["validation"] == h["validation"] and h["mode"] == initial["mode"]
    assert h["pins"] == initial["pins"] and all(sha(k) == v for k, v in h["pins"].items())
    assert initial["training_parameters"] == h["pretraining_parameters"]
    assert h["mixture"] == sha(PUBLIC / "mixture.json")
    assert h["step"] == STEPS and h["targets"] == B * L * STEPS
    assert sha(BASE / "resume.pt") == h["resume_sha256"]
    assert sha(BASE / "positions.npy") == read(PUBLIC / "mixture.json")["files"]["positions.npy"]
    assert np.load(BASE / "positions.npy", mmap_mode="r").shape == (STEPS, B)
    curves = h["curve"]
    assert curves == read(BASE / "curve.json")
    assert [u["step"] for u in curves] == [4, 16, *range(64, STEPS + 1, 64)]
    for u in curves:
        t = u["step"]
        warm = t / 1024
        lr = 0.0008 * min(
            warm, 0.08 + 0.92 * math.cos(math.pi / 2 * max(0, t - 1024) / (STEPS - 1024)) ** 2
        )
        assert abs(lr - u["lr"]) < 1.0e-12
        assert all(math.isfinite(v) and v >= 0 for v in u.values())
    assert all(a["elapsed"] < b["elapsed"] for a, b in zip(curves, curves[1:]))
    dev = h["evaluations"]
    assert [u["step"] for u in dev] == list(range(1024, STEPS + 1, 1024))
    for r in dev:
        assert set(r["per_source"]) == set(SOURCES)
        assert abs(np.mean(list(r["per_source"].values())) - r["loss"]) < 1e-10
    best = min(dev, key=lambda z: z["loss"])
    chosen = dev[-1] if dev[-1]["loss"] <= best["loss"] + 0.02 else best
    assert chosen == h["selected"] and best == h["best"]
    for step in h["kept"]:
        record = dev[step // 1024 - 1]
        assert sha(BASE / "checkpoints" / record["file"]) == record["weights"]
    return h, dev[OLD // 1024 - 1], chosen


def power(r):
    period = r["end"]["time"] - r["start"]["time"]
    intervals = []
    for a, b in zip(r["start"]["boards"], r["end"]["boards"], strict=True):
        if a["uuid"] != b["uuid"] or a["id"] != b["id"] or b["millijoules"] <= a["millijoules"]:
            raise ValueError("meter restart")
        joules = (b["millijoules"] - a["millijoules"]) * 1.0e-3
        intervals.append(dict(physical=a["id"], joules=joules, mean_watts=joules / period))
    return dict(
        seconds=period,
        elapsed=r["total_wall"],
        world=r["world"],
        intervals=intervals,
        kwh=sum(v["joules"] for v in intervals) / 3600000,
        devices=r["devices"],
        run=r["run"],
    )


def combine(data):
    return {
        k: dict(count=n, correct=hits, loss=loss / n, accuracy=hits / n)
        for k, (n, hits, loss) in data.items()
        if n
    }


@torch.inference_mode()
def score(h, record, dev):
    t = time.perf_counter()
    net = StreamLM(LanguageConfig(**h["config"]))
    path = BASE / "checkpoints" / record["file"]
    net.load_state_dict(load_file(str(path)), strict=True)
    net.eval()
    assert net.parameters_by_part() == record["parameters"]
    assert torch.equal(
        net.dic.unpack, torch.from_numpy(np.load(BASE / "ranking.npz")["rank"]).long().argsort()
    )
    assert all(p.isfinite().all() for p in net.parameters())
    allstats = defaultdict(lambda: [0, 0, 0.0])
    sets = {}
    for k, rows in dev.items():
        stats = defaultdict(lambda: [0, 0, 0.0])
        windows = []
        for row in rows:
            y = row[1:]
            logits = net(row[None, :-1]).squeeze(0)
            nll = logits.logsumexp(dim=-1) - logits[torch.arange(len(y)), y]
            tail = net.dic.unpack[y] >= net.cfg.vocabulary - net.cfg.tail
            exact = logits.argmax(-1) == y
            windows.append(float(nll.double().mean()))
            for key, m in (("all", torch.ones_like(tail)), ("frequent", ~tail), ("tail", tail)):
                summary = int(m.sum()), int(exact[m].sum()), float(nll[m].double().sum())
                for index, v in enumerate(summary):
                    stats[key][index] += v
                    allstats[key][index] += v
        result = combine(stats)
        diff = result["all"]["loss"] - record["per_source"][k]
        sets[k] = dict(metrics=result, windows=windows, cpu_minus_bf16=diff)
        print(
            record["step"], k, len(rows), round(diff, 6), round(time.perf_counter() - t, 1), flush=True
        )
    return dict(
        step=record["step"],
        weight=record["weights"],
        size=path.stat().st_size,
        parameters=record["parameters"],
        equal_source_nats=np.mean([np.mean(x["windows"]) for x in sets.values()]),
        token_weighted=combine(allstats),
        sources=sets,
        seconds=time.perf_counter() - t,
        max_absolute_drift=max(abs(x["cpu_minus_bf16"]) for x in sets.values()),
    )


def paired(a, b):
    rng = np.random.default_rng(20261230)
    draws = np.zeros(10000)
    details = {}
    for k, rows in a["sources"].items():
        delta = np.array(rows["windows"]) - np.array(b["sources"][k]["windows"])
        picks = rng.integers(len(delta), size=(len(draws), len(delta)))
        draws += delta[picks].mean(axis=1) / len(a["sources"])
        details[k] = dict(windows=len(delta), nats=delta.mean(), improved=int((delta > 0).sum()))
    return dict(
        equal_source_nats_saved=a["equal_source_nats"] - b["equal_source_nats"],
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        by_source=details,
        draws=len(draws),
        seed=20261230,
    )


def main(pin):
    start = time.perf_counter()
    root = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip().strip(
        "/"
    )
    q, p = map(int, (root / "cpu.max").read_text().split())
    mem = int((root / "memory.max").read_text())
    assert q <= p and mem <= 4 * 2**30 and not int((root / "memory.swap.max").read_text())
    assert torch.get_num_threads() == 1 and not os.environ["CUDA_VISIBLE_DEVICES"]
    out = PUBLIC / "replay.json"
    if out.exists():
        raise FileExistsError(out)
    h, parent, choice = check(pin)
    measures = list(map(power, h["sessions"]))
    dev = {name: samples(name, i, h["validation"][name]) for i, name in enumerate(SOURCES)}
    assert sum(len(x) for x in dev.values()) == 386
    print("authenticated", choice["weights"], flush=True)
    a = score(h, parent, dev)
    b = score(h, choice, dev)
    checks = dict(
        verified=all(m["max_absolute_drift"] <= 0.02 for m in (a, b)),
        sessions=measures,
        full_throughput=h["targets"] / sum(m["elapsed"] for m in measures),
        kwh=sum(m["kwh"] for m in measures),
        targets=h["targets"],
        dev_targets=386 * 1024,
        first=a,
        chosen=b,
        improvement=paired(a, b),
        plan=PLAN,
        terminal=pin,
        script=sha(__file__),
        start=sha(PUBLIC / "initial.json"),
        timing=dict(
            wall=time.perf_counter() - start,
            cpu=time.process_time(),
            peak=int((root / "memory.peak").read_text()),
            swap=int((root / "memory.swap.peak").read_text()),
        ),
    )
    write(out, checks)
    print("sealed", sha(out), checks["verified"], checks["improvement"]["interval"])


if __name__ == "__main__":
    main(sys.argv[1])
