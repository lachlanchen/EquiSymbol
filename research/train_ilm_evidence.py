"""Matched long and short supervision of the original visual endpoint predictor."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from research import prepare_ilm_evidence as data, train_stream_horizon as base
from research.stream_legend import read, sha, write
from radial.stream_image_pointer import Page
from radial.stream_glance import Selector

REG = data.HOME / "jobs.json"
ARMS = ("short", "long")
CODES = sorted(
    set(
        [
            *base.CODE,
            "radial/stream_attention_transfer.py",
            "radial/stream_thumbnail.py",
            str(Path(__file__).relative_to(Path.cwd())),
        ]
    )
)


def ancestry():
    if not __debug__ or sha(data.MATERIAL) != data.PARENT:
        raise ValueError("Need the unchanged conditional fit")
    prior = read(data.MATERIAL)
    if sha(prior["file"]) != prior["weights"] or prior["parameters"] != 381666:
        raise ValueError("Prior weights changed")
    return prior


def manifest(pin):
    spec = data.require(pin, fit=True)
    course = spec["training"]
    assert course["pairs"] >= 512 and course["requests"] == course["pairs"] * 32
    return dict(
        source=pin,
        parent=data.PARENT,
        weights=ancestry()["weights"],
        steps=course["steps"],
        presentations=course["requests"],
        padded=course["padded"],
        rate=base.previous.RATE,
        seed=base.plan.SEED,
        arms=list(ARMS),
        code={f: sha(f) for f in CODES},
        limits=dict(host_gib=14, allocation_gib=18, wall_seconds=2700),
    )


def authenticate(reg):
    if not reg or sha(REG) != reg or not __debug__:
        raise ValueError("External job fingerprint required")
    m = read(REG)
    assert m == manifest(m["source"])
    return m


def materialize(weights, model):
    net = Selector("shift")
    net.load_state_dict(load_file(weights), strict=True)
    assert net.dimensions()["total"] == 381666 and base.earlier.signature(net) == model
    return net


class Tape:
    def __init__(self, device):
        f = data.BANK
        self.menu = read(f / "menu.json")
        rows = np.load(f / "rows.npy", allow_pickle=False)
        tags = np.fromfile(f / "index.bin", "<u2")
        pos = np.fromfile(f / "positions.bin", "u1").reshape(-1, data.SIDE)
        bank = np.load(f / "bank.npy", allow_pickle=False)
        assert len(tags) == len(pos) == rows[:, :2].sum() and tags.min() > 0 and tags.max() < len(bank)
        assert np.array_equal(np.cumsum(rows[:, 0] + rows[:, 1]) - (rows[:, 0] + rows[:, 1]), rows[:, 2])
        assert np.all(
            (0 < rows[:, 0])
            & (rows[:, 0] <= rows[:, 3])
            & (rows[:, 3] <= rows[:, 4])
            & (rows[:, 4] < rows[:, 0] + rows[:, 1])
        )
        assert all(
            8 <= len(s["long"]) == len(s["short"]) <= 32 and 0 < s["pad"] <= 960 for s in self.menu
        )
        self.keys = torch.from_numpy(tags.astype("i4")).to(device)
        self.layout = torch.from_numpy(pos).to(device)
        self.bank = torch.from_numpy(bank).to(device)
        self.rows = torch.from_numpy(rows).to(device)
        self.arange = torch.arange(960, device=device)[None, :]
        self.steps = {
            arm: torch.as_tensor(sum((e[arm] for e in self.menu), []), device=device, dtype=torch.long)
            for arm in ARMS
        }
        self.offsets = np.cumsum([0] + [len(e["long"]) for e in self.menu]).tolist()

    def batch(self, i, arm):
        t = self.menu[i]["pad"]
        ii = self.steps[arm][self.offsets[i] : self.offsets[i + 1]]
        row = self.rows[ii]
        r = self.arange[:, :t]
        valid = r < row[:, :2].sum(1, keepdim=True)
        idx = (row[:, 2:3] + r).masked_fill(~valid, 0)
        words = self.keys[idx].masked_fill(~valid, 0)
        xy = self.layout[idx].masked_fill(~valid[..., None], 0)
        return Page(words, xy, None, row[:, :2]), row[:, 3:4], row[:, 4:5]


def update(layer, opt, tape, arm, i, cuda=True):
    page, a, b = tape.batch(i - 1, arm)

    def task(part):
        endpoints = layer.ends(layer.states(page, tape.bank))
        y, starts = base.mass(endpoints, layer.length, page.sizes, a, b)
        loss = -y.mean()
        with torch.no_grad():
            long = (b - a + 1) > 96
            n = long.sum()
            torch._assert_async(n == (len(a) // 8 if arm == "long" else 0), "wrong exposure")
            return loss, torch.stack(
                (
                    loss,
                    loss.new_tensor(len(y)),
                    n,
                    -y.sum(),
                    -y.masked_fill(~long[:, 0], 0).sum(),
                    (starts.argmax(1) == a[:, 0]).sum(),
                    loss.new_tensor(len(y) * starts.size(1)),
                )
            ).detach().double()

    return base.lesson.update(layer, opt, "find", i, len(tape.menu), task, cuda=cuda)


def guard(start):
    info = base.guard(start)
    if info["wall_seconds"] >= 2700:
        raise RuntimeError("Exceeded window")
    return info


def fit(pin, registration, arm):
    start = perf_counter()
    cfg = authenticate(registration)
    if arm not in ARMS or cfg["source"] != pin:
        raise ValueError("Wrong input or training arm")
    target = data.HOME / f"{arm}.json"
    private = data.LOCAL / arm
    if private.exists() or target.exists():
        raise ValueError("Single fit only")
    with base.job(0.64) as owner:
        assert owner.world == 1 and torch.get_num_threads() == 1
        entry = base.energy(owner.gpus)
        prior = ancestry()
        layer = materialize(prior["file"], prior["final"])
        opt = base.setup(layer, owner.device)
        tape = Tape(owner.device)
        total = len(tape.menu)
        assert total == cfg["steps"] and tape.offsets[-1] == cfg["presentations"]
        private.mkdir(exist_ok=False)
        history = []
        acc = None
        last = 0
        torch.cuda.synchronize()
        begin = now = perf_counter()
        for i in range(1, total + 1):
            stats = update(layer, opt, tape, arm, i)
            acc = stats if acc is None else acc + stats
            if i % 128 and i != total:
                continue
            loss, n, nl, nll, lng, hit, wide, norm = acc.tolist()
            stop = perf_counter()
            record = dict(
                first=last + 1,
                last=i,
                presentations=int(n),
                long=int(nl),
                nll=nll / n,
                long_nll=lng / nl if nl else None,
                starts=int(hit),
                mean_gradient=norm / (i - last),
                mean_loss=loss / (i - last),
                padded=int(wide),
                seconds=stop - now,
            )
            history.append(record)
            check = guard(start)
            write(private / "progress.json", dict(arm=arm, last=record))
            print(
                arm, i, round(nll / n, 4), int(hit), round(stop - now, 2), check["allocated"], flush=True
            )
            acc = None
            last = i
            now = stop
        final = base.earlier.signature(layer)
        assert final != prior["final"] and sum(h["long"] for h in history) == (
            cfg["presentations"] // 8 if arm == "long" else 0
        )
        for k in ("presentations", "padded"):
            assert sum(h[k] for h in history) == cfg[k]
        path = private / "weights.safetensors"
        save_file(base.earlier.weights(layer), str(path))
        materialize(str(path), final)
        write(
            target,
            dict(
                arm=arm,
                source=pin,
                registration=registration,
                steps=total,
                parameters=prior["parameters"],
                file=str(path),
                weights=sha(path),
                bytes=path.stat().st_size,
                final=final,
                initial=prior["final"],
                history=history,
                begin_energy=entry,
                train_seconds=stop - begin,
                last_energy=base.energy(owner.gpus),
                invocation=os.environ["INVOCATION_ID"],
                torch=str(torch.__version__),
                cost=guard(start),
            ),
        )
        print(arm, sha(target), sha(path), flush=True)


def restore(pin, external, arm):
    if arm == "parent":
        assert external == data.PARENT
        info = ancestry()
    else:
        path = data.HOME / f"{arm}.json"
        if arm not in ARMS or sha(path) != external:
            raise ValueError("Unverified fit")
        info = read(path)
        cfg = authenticate(info["registration"])
        assert (
            info["source"] == cfg["source"] == pin
            and info["steps"] == cfg["steps"]
            and info["arm"] == arm
        )
        assert info["initial"] == ancestry()["final"] and sha(info["file"]) == info["weights"]
    return materialize(info["file"], info["final"])


if __name__ == "__main__":
    if len(sys.argv) == 2:
        data.cpu()
        if REG.exists():
            raise ValueError("Already registered")
        write(REG, manifest(sys.argv[1]))
        print(sha(REG))
    else:
        fit(*sys.argv[1:])
