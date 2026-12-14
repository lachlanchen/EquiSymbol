"""Estimate the three registered additional models under the earlier schedule."""

from __future__ import annotations
from math import isfinite
import mmap
from time import perf_counter
import sys

import torch
import numpy as np
from safetensors.torch import load_file, save_file

from radial.stream_state_pointer import Selector, ARMS
from radial.stream_pointer_vision import AUX
from research import train_stream_image_pointer as base
from research import observe_stream_glyph_states as obs
from research.stream_legend import sha, read, write

lens = base.lens
loader = base.loader
parameters = base.parameters
update = base.update
tensors = base.tensors
digest = base.digest
SCRIPT = "research/train_stream_state_pointer.py"


class Views:
    """A sliced view of two files, with bounded conversion to a contiguous matrix."""

    def __init__(self, heads, states):
        if (
            heads.ndim != 2
            or heads.dtype != np.uint8
            or states.ndim != 2
            or states.dtype != np.uint8
            or len(heads) != len(states)
        ):
            raise ValueError("Expected two matched byte matrices")
        self.heads = heads
        self.states = states
        self.shape = (len(heads), heads.shape[1] + states.shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise IndexError("Use a contiguous range of cells")
        return Views(self.heads[key], self.states[key])

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Contiguous conversion requires a copy")
        if self.shape[0] * self.shape[1] > 32 * 2**20:
            raise ValueError("Join at most 32 MiB at once")
        return np.concatenate((self.heads, self.states), axis=1, dtype=dtype)

    def discard(self):
        for z in (self.heads, self.states):
            if isinstance(z, np.memmap):
                z._mmap.madvise(mmap.MADV_DONTNEED)
                z._mmap.madvise(mmap.MADV_RANDOM)


def training_examples(device):
    rows, keys = lens.data.rows()
    layout = np.memmap(loader.struct.FILE, "u1", "r").reshape(-1, AUX)
    gold = np.fromfile(lens.data.DIR / "positions", "<u4")
    attention = np.memmap(obs.previous.files("native")[0], "u1", "r").reshape(-1, obs.features.HEADS)
    states = np.memmap(obs.BANK, "u1", "r").reshape(-1, obs.WIDTH)
    views = Views(attention, states)
    assert views.shape == (len(keys), obs.features.TOTAL)
    stream = loader.Measurements(rows, keys, gold, layout, views, device)
    views.discard()
    return stream


def paths(arm):
    if arm not in ARMS:
        raise ValueError("Choose a registered observation pair")
    return obs.PUBLIC / f"fit-{arm}.json", obs.LOCAL / f"{arm}.safetensors"


def record(arm, pin):
    control = base.checked("native", obs.PARENT)
    assert sha(obs.OUT) == pin
    return dict(
        arm=arm,
        script=sha(SCRIPT),
        source=obs.bind(),
        observations=pin,
        control=obs.PARENT,
        control_files=control["bindings"],
    )


def checked(arm, pin):
    path, file = paths(arm)
    if not __debug__ or not pin or sha(path) != pin:
        raise ValueError("Authenticate the original state")
    x = read(path)
    assert x["version"] == "state/1" and x["file"] == str(file) and sha(file) == x["weights"]
    control = base.checked("native", obs.PARENT)
    d = record(arm, x["observations"])
    assert all(x[k] == v for k, v in d.items())
    assert x["evidence"] == [x["observations"]] and x["dimensions"] == Selector(arm).dimensions()
    assert (
        x["cost"]["allocated"] < 21 * 2**30
        and not x["cost"]["swap"]
        and x["cost"]["wall_seconds"] < 14400
    )
    assert all(x[k] == control[k] for k in ("requests", "updates", "start", "seed", "sites"))
    assert len(x["epochs"]) == loader.EPOCHS and [t["order"] for t in x["epochs"]] == [
        t["order"] for t in control["epochs"]
    ]
    return x


def train(arm, pin):
    t = perf_counter()
    lens.numerical()
    torch.set_num_threads(1)
    evidence = [pin]
    path, file = paths(arm)
    tmp = file.with_suffix(".partial")
    if any(p.exists() for p in [path, file, tmp]):
        raise FileExistsError("Keep earlier states and receipts")
    contract = record(arm, *evidence)
    evidence_bank = obs.verified(pin)
    ctrl = base.checked("native", obs.PARENT)
    assert ctrl["evidence"] == [obs.SOURCE, ctrl["evidence"][1], obs.HEADS]
    base.checks("native", *ctrl["evidence"])
    assert evidence_bank["fit_attention"] == read(obs.previous.files("native")[1])["measurements"]
    print("verified", arm, round(perf_counter() - t, 2), flush=True)
    with lens.job(0.826) as run:
        energy_before = lens.energy(run.gpus)
        device = run.device
        training = training_examples(device)
        bank = torch.from_numpy(lens.load()[0]).to(device)
        rows = training.rows
        assert len(rows) == 67442 and bank.shape == (10832, 384) and bank.dtype == torch.float16
        schedule = loader.plans(rows)
        order = [loader.fingerprint(v) for v in schedule]
        total = sum(map(len, schedule))
        assert total == 13575
        torch.manual_seed(loader.SEED)
        net = Selector(arm)
        orig = tensors(net)
        assert digest(orig) == ctrl["start"] and order == [e["order"] for e in ctrl["epochs"]]
        net.to(device).train()
        optimizer = parameters(net, True)
        steps = 0
        seen = 0
        trace = []
        epochs = []
        torch.cuda.synchronize()
        init = perf_counter() - t
        print("ready", arm, total, net.dimensions(), training.cut, round(init, 1), flush=True)
        clock = perf_counter()
        for number, batches in enumerate(schedule, 1):
            d0 = perf_counter()
            stats = torch.zeros((3, 2), device=device, dtype=torch.float64)
            norms = torch.zeros((len(batches),), device=device)
            nsites = 0
            for j, (n, ids) in enumerate(batches):
                page, truth = training.batch(n, ids)
                steps += 1
                rate = loader.learning_rate(steps, total)
                losses, hits, norm = update(net, bank, optimizer, page, truth, rate)
                norms[j] = norm
                lang = torch.as_tensor(np.array(rows["task"][ids], dtype=np.int64), device=device)
                for i, mask in enumerate((lang == 0, lang == 1)):
                    stats[0, i] += mask.sum()
                    stats[1, i] += (losses.double() * mask).sum()
                    stats[2, i] += (hits & mask).sum()
                nsites += int((rows["question"][ids] + rows["page"][ids]).sum())
                seen += len(ids)
                if steps == 1 or steps % 500 == 0 or j + 1 == len(batches):
                    data = stats.cpu().numpy()
                    assert np.isfinite(data).all()
                    budget = lens.limits(t, run)
                    row = dict(
                        epoch=number,
                        step=steps,
                        requests=seen,
                        lr=rate,
                        nats=float(data[1].sum() / data[0].sum()),
                        exact=int(data[2].sum()),
                        examples=int(data[0].sum()),
                        peak=budget["allocated"],
                        elapsed=perf_counter() - clock,
                    )
                    print(
                        "progress",
                        steps,
                        round(row["nats"], 5),
                        row["exact"],
                        row["examples"],
                        round(row["elapsed"], 2),
                        row["peak"],
                        flush=True,
                    )
                    trace.append(row)
            assert data[0].tolist() == [57820, 9622 * 3]
            peak = norms.max().item()
            assert isfinite(peak)
            epochs.append(
                dict(
                    epoch=number,
                    batches=len(batches),
                    order=order[number - 1],
                    observations=data[0].astype(int).tolist(),
                    nats=(data[1] / data[0]).tolist(),
                    exact=data[2].astype(int).tolist(),
                    max_norm=peak,
                    clipped=int((norms > 1).sum()),
                    cells=nsites,
                    seconds=perf_counter() - d0,
                )
            )
        torch.cuda.synchronize()
        elapsed = perf_counter() - clock
        energy_after = lens.energy(run.gpus)
        state = tensors(net)
        assert all(torch.isfinite(p).all() for p in state.values())
        delta = {k: int((v != orig[k]).sum()) for k, v in state.items()}
        assert (
            sum(delta.values())
            and seen == 433430
            and steps == total
            and record(arm, *evidence) == contract
        )
        save_file(state, str(tmp))
        restored = load_file(str(tmp))
        assert set(restored) == set(state) and all(torch.equal(v, restored[k]) for k, v in state.items())
        net.load_state_dict(restored, strict=True)
        cost = lens.limits(t, run)
        tmp.rename(file)
        card = dict(
            version="state/1",
            **contract,
            file=str(file),
            evidence=evidence,
            weights=sha(file),
            start=digest(orig),
            terminal=digest(state),
            delta=delta,
            dimensions=net.dimensions(),
            seed=loader.SEED,
            epochs=epochs,
            updates=steps,
            requests=seen,
            sites=sum(e["cells"] for e in epochs),
            cache_positions=training.cut,
            setup=init,
            seconds=elapsed,
            trace=trace,
            energy_before=energy_before,
            energy_after=energy_after,
            cost=cost,
            precision="bf16 CUDA autocast, FP32 weights, endpoints in FP32 after contraction",
            versions=dict(torch=str(torch.__version__), numpy=str(np.__version__)),
        )
        write(path, card)
        print("terminal", arm, sha(path), card["weights"], cost, flush=True)


if __name__ == "__main__":
    train(*sys.argv[1:])
