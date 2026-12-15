"""Train the shared 18-channel residual on exact original visual measurements."""

from __future__ import annotations
import os
import numpy as np
from time import perf_counter
import sys

import torch
from safetensors.torch import load_file, save_file

from radial.stream_glance import Selector
from radial.stream_glance_reader import Reader
from radial.stream_anchor_field import (
    Anchored,
    ARMS,
    DESIGN,
    COLS,
    columns,
    measures,
    compiled as kernel,
)
from research import prepare_stream_anchors as cache
from pathlib import Path
from research import train_stream_parallel as prev
from research.emit_stream_inline import cpu
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, write, sha

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/anchors/")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/anchors/")
REG = PUBLIC / "jobs.json"
FIXED = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
CODE = (
    *prev.CODES,
    "research/train_stream_parallel.py",
    "research/train_stream_anchors.py",
    *cache.CODE,
)
setup = prev.setup
plan = prev.plan
earlier = prev.earlier


def prepare(info, device, arm, measurements):
    meta = cache.verify(measurements)
    assert kernel()[1] == meta["engine"]
    order, legacy, paired = prev.prepare(info, device)
    # Stage slices directly to the training device. Keep the original
    # feature columns untouched and release the old array on replacement.
    used = columns(arm)
    for name, table in zip(cache.TYPES, (legacy, paired), strict=True):
        record = meta["tables"][name]
        x = np.memmap(cache.CACHE / name, "u1", "r").reshape(-1, COLS)
        assert len(x) == len(table.layout) and len(table.roster) == record["rows"]
        # Independent fresh read of three training positions, after
        # transferring their key vector to the current device.
        accepted = (
            np.flatnonzero(table.roster["task"] == 0)
            if name == "legacy"
            else np.arange(len(table.roster))
        )
        for i in [0, len(accepted) // 2, -1]:
            row = table.roster[accepted[i]]
            a, m, n = [int(row[k]) for k in ("keys", "question", "page")]
            seq = table.keys[a : a + m + n].cpu().numpy()
            assert not x[a : a + m].any()
            assert np.array_equal(x[a + m : a + m + n], measures(seq, m))
        dest = torch.empty((len(x), 33), device=device, dtype=torch.uint8)
        dest[:, :18].copy_(table.layout)
        for start in range(0, len(x), 2**18):
            y = np.ascontiguousarray(x[start : start + 2**18, :][:, used])
            dest[start : start + len(y), 18:].copy_(torch.from_numpy(y))
        table.layout = dest
        del x, dest
    return order, legacy, paired


def initialize(parent, arm):
    net = Anchored(arm)
    missing, unexpected = net.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == sorted(
        "extension." + k for k in net.extension.state_dict()
    )
    return net


def update(arm, model, opt, sources, i, cuda=True):
    if arm != model.extension.method:
        raise ValueError("Unexpected anchor condition")
    return prev.update("more", model, opt, sources, i, cuda)


measured = prev.measured


def manifest(compiled):
    if not __debug__ or sha(prev.REG) != FIXED or sha(PUBLIC / "design.md") != DESIGN:
        raise ValueError("Changed paired reader or registered comparison")
    previous = prev.manifest(compiled)
    assert read(prev.REG) == previous
    with torch.random.fork_rng(devices=[]):
        net = Anchored("ordered")
    total = sum(p.numel() for p in net.parameters())
    assert total == 381936 and total - previous["parameters"] == 270
    return dict(
        plan=DESIGN,
        paired=FIXED,
        compiled=compiled,
        earlier=previous["earlier"],
        total=previous["total"],
        arms=list(ARMS),
        rate=prev.RATE,
        seed=plan.SEED,
        endpoint=previous["parameters"],
        parameters=total,
        projection=earlier.signature(net.extension),
        measurements=sha(cache.DATA),
        control="more",
        code={k: sha(k) for k in CODE},
    )


def register(pin):
    if REG.exists() or pin != sha(cache.DATA):
        raise ValueError("Require unchanged comparison")
    cpu()
    cache.verify(pin)
    record = manifest(read(prev.REG)["compiled"])
    write(REG, record)
    print("registered", sha(REG), record["parameters"])


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown condition")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def guard(start, limit=3600):
    cost = earlier.guard(start)
    if (
        cost["wall_seconds"] >= limit
        or cost["cgroup_peak"] > 14 * 2**30
        or cost["allocated"] >= 18 * 2**30
    ):
        raise RuntimeError("Resource limit exceeded")
    return cost


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta == manifest(meta["compiled"])
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        parent = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(parent)
        assert initial == evidence["final"]
        assert parent.dimensions()["total"] == meta["endpoint"]
        net = initialize(parent, arm)
        assert sum(p.numel() for p in net.parameters()) == meta["parameters"]
        assert earlier.signature(net.extension) == meta["projection"]
        origin = earlier.signature(net)
        opt = setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            origin=origin,
            projection=meta["projection"],
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = prepare(read(plan.REPORT), owner.device, arm, meta["measurements"])
        if root.exists():
            state = earlier.resume(root, net, opt, tags)
        else:
            root.mkdir(parents=True, exist_ok=False)
            state = dict(job=tags, step=0, history=[], runs=[])
        before = i = state["step"]
        session = dict(start=i, invocation=os.environ["INVOCATION_ID"], energy=entry)
        state["runs"].append(session)
        torch.cuda.synchronize()
        begin = since = perf_counter()
        acc = None
        for i in range(before + 1, tags["total"] + 1):
            val = update(arm, net, opt, sources, i)
            acc = val if acc is None else acc + val
            if i % 128 and i != tags["total"]:
                continue
            summary = measured(acc, i - before)
            moment = perf_counter()
            now = guard(start)
            session.update(step=i, seconds=moment - begin, resources=now)
            row = dict(begin=before, step=i, seconds=moment - since, **summary)
            state["history"].append(row)
            state["step"] = i
            print(
                arm,
                i,
                round(summary["nll"], 5),
                round(summary["exact"], 5),
                round(moment - since, 3),
                now["allocated"],
                flush=True,
            )
            if not i % 1024 or i == tags["total"]:
                earlier.save(root, net, opt, state)
            write(root / "progress.json", dict(step=i, record=row, job=tags))
            acc = None
            since = moment
            before = i
        terminal = read(root / "cursor.json")
        history = state["history"]
        assert history[0]["begin"] == 0 and i == terminal["step"] == tags["total"] == history[-1]["step"]
        assert all(a["step"] == b["begin"] for a, b in zip(history, history[1:]))
        assert sum(x["questions"] for x in history) == meta["total"]["presentations"]
        assert 2 * sum(x["pairs"] for x in history) == meta["total"]["new"] + meta["total"]["cmrc"]
        learned = earlier.signature(net)
        assert learned == terminal["tensors"] != origin
        assert earlier.signature(net.extension) != meta["projection"]
        base = Selector("shift")
        keys = base.state_dict().keys()
        base.load_state_dict({k: v for k, v in net.state_dict().items() if k in keys}, strict=True)
        assert earlier.signature(base) != initial
        serving = net
        final = earlier.signature(serving)
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(serving), str(file))
        restored = Anchored(arm)
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            final=final,
            learned=learned,
            served=sum(p.numel() for p in serving.parameters()),
            file=str(file),
            weights=sha(file),
            bytes=file.stat().st_size,
            recovery=sha(root / "cursor.json"),
            checkpoint=terminal["checkpoint"],
            history=history,
            progress=sha(root / "history.json"),
            runs=state["runs"],
            train_seconds=sum(h["seconds"] for h in history),
            last_energy=energy(owner.gpus),
            cost=guard(start),
        )
        write(target, record)
        print("fit", arm, sha(target), record["cost"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
