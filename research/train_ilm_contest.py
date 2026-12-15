"""Same production optimizer and paired maximum risk on controlled competing-site lessons."""

import os
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from radial.stream_glance_reader import Reader
from radial.stream_glance import Selector
from radial.stream_image_pointer import Page
from radial.stream_exchange_risk import risk
from research import compile_ilm_contest as plan, train_stream_swaps as prior
from research.train_stream_swaps import earlier, parallel, lesson, job, energy, measured, guard
from research.stream_legend import sha, read, write

PUBLIC = plan.PUBLIC
PRIVATE = plan.PRIVATE
ARMS = plan.ARMS
REG = PUBLIC / "jobs.json"
CODES = (*prior.CODES, *plan.BIND, "research/train_ilm_contest.py")


class Inputs:
    def __init__(self, device):
        def load(file):
            return torch.from_numpy(np.load(plan.STORE / file, mmap_mode="c", allow_pickle=False)).to(
                device
            )

        self.menu = load("menu.npy").long()
        self.bank = torch.from_numpy(
            np.load(plan.core.STORE / "bank.npy", mmap_mode="c", allow_pickle=False)
        ).to(device)
        self.raw = torch.from_numpy(np.memmap(plan.STORE / "cells", "<i4", "c").reshape(-1, 2)).to(
            device
        )
        self.pos = torch.from_numpy(np.memmap(plan.STORE / "layout", "u1", "c").reshape(-1, 18)).to(
            device
        )
        self.seq = torch.arange(960, device=device)[None]
        assert self.menu.shape == (plan.STEPS, 2, 4, 4, 5) and len(self.raw) == len(self.pos)
        assert self.bank.shape[1] == 256 and self.bank.dtype == torch.float16

    def batch(self, i, arm):
        if arm not in ARMS or not 1 <= i <= plan.STEPS:
            raise ValueError("Invalid lesson")
        menu = self.menu[i - 1, ARMS.index(arm)].reshape(-1, 5)
        sizes = menu[:, :2]
        invalid = self.seq >= sizes.sum(1, keepdim=True)
        offsets = (self.seq + menu[:, 2:3]).masked_fill(invalid, 0)
        keys = self.raw[offsets, menu[:, 4:5]].masked_fill(invalid, 0)
        layout = self.pos[offsets].masked_fill(invalid[:, :, None], 0)
        return Page(keys, layout, None, sizes), menu[:, 3]


def update(arm, model, opt, sources, i, cuda=True):
    page, target = sources.batch(i, arm)

    def forward(part):
        assert part == 0
        return risk(model(page, sources.bank), target, "worst")

    return lesson.update(model, opt, "find", i, plan.STEPS, forward, cuda=cuda)


def manifest(pin, startpin):
    doc = plan.verify(pin)
    base = earlier.document("find", "shift", startpin, sha(earlier.REG), sha(earlier.ADMISSION))
    assert base["weights"] == sha(base["file"])
    return dict(
        compiled=pin,
        parent=startpin,
        code={k: sha(k) for k in CODES},
        earlier=sha(earlier.REG),
        parameters=381666,
        arms=list(ARMS),
        total=dict(
            steps=plan.STEPS,
            presentations=doc["samples"],
            positions=doc["positions"],
            padded=doc["padded"],
        ),
        rate=parallel.RATE,
        seed=parallel.plan.SEED,
        input_seed=plan.SEED,
        scheduler=plan.core.SEED,
        method="worst",
    )


def register(pin, startpin):
    root = plan.core.cpu()
    if REG.exists():
        raise ValueError("Existing registration")
    record = manifest(pin, startpin)
    sources = Inputs("cpu")
    model = Reader.load("shift", startpin, device="cpu").layer.eval()
    with torch.no_grad():
        for arm in ARMS:
            for step in (1, 2, 3, 4, plan.STEPS):
                page, target = sources.batch(step, arm)
                pred = model(page, sources.bank)
                loss, metrics = risk(pred, target, "worst")
                assert torch.isfinite(loss) and torch.isfinite(metrics).all()
                blocks = pred.reshape(4, 2, 2, -1)
                assert torch.equal(blocks[::2, 0], blocks[::2, 1])
                assert not torch.equal(blocks[1::2, 0], blocks[1::2, 1])
            print("input integrity", arm, flush=True)
    assert int((root / "memory.swap.peak").read_text()) == 0
    write(REG, record)
    print("registered", sha(REG), record["total"], flush=True)


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Unknown continuation")
    return PUBLIC / f"{arm}.json", PRIVATE / arm


def fit(pin, startpin, arm):
    start = perf_counter()
    target, root = paths(arm)
    if not __debug__ or target.exists() or not pin or sha(REG) != pin:
        raise ValueError("Need published registration, one fit per condition")
    with job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = energy(owner.gpus)
        meta = read(REG)
        assert meta["parent"] == startpin and meta == manifest(meta["compiled"], startpin)
        evidence = earlier.document("find", "shift", startpin, meta["earlier"], sha(earlier.ADMISSION))
        net = Reader.load("shift", startpin, device=owner.device).layer
        initial = earlier.signature(net)
        assert initial == evidence["final"]
        assert net.dimensions()["total"] == meta["parameters"]
        opt = parallel.setup(net, owner.device)
        tags = dict(
            registration=pin,
            ancestor=startpin,
            arm=arm,
            initial=initial,
            parameters=meta["parameters"],
            torch=str(torch.__version__),
            total=meta["total"]["steps"],
        )
        sources = Inputs(owner.device)
        assert arm in ARMS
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
        assert all(0 <= x["intervention_all"] <= 1 for x in history)
        final = earlier.signature(net)
        assert final == terminal["tensors"] != initial
        file = root / "weights.safetensors"
        if not file.exists():
            save_file(earlier.weights(net), str(file))
        restored = Selector("shift")
        restored.load_state_dict(load_file(str(file)), strict=True)
        assert earlier.signature(restored) == final
        write(root / "history.json", history)
        record = dict(
            **tags,
            steps=i,
            final=final,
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
