"""Benchmark the same anonymous mask-to-row task by eager calls and graph replay."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from radial.ilm import graph_lookup
from research import compare_ilm_hands as compare, emit_ilm_hands as run, prepare_ilm_hands as data
from research.stream_legend import sha, read, write

PUB = data.PUB / "graph"
HOME = data.HOME / "graph"
FREEZE = PUB / "freeze.json"
TRIALS = ("detached", "qwen", "half")
PASSES = ("eager", "graph")
PANELS = {"single": (64, 1), "batch": (2048, 256)}
REPS = 5
PROTOCOL = "d7ae71b20cfbb7d238404b8fb0bed71fde500a2ab2bcb890edecb207ed942539"


def binding(pin):
    protocol = PUB / "protocol.md"
    if not __debug__ or sha(protocol) != PROTOCOL or sha(run.FROZEN) != pin:
        raise ValueError("locked graph protocol and optical observation digests required")
    return dict(
        protocol=PROTOCOL,
        archive=pin,
        program=sha(Path(__file__)),
        lookup=sha(graph_lookup.__file__),
        verify=sha(compare.__file__),
    )


def combos():
    return [(arm, mode) for mode in PASSES for arm in TRIALS]


def features(f, descriptions):
    low = deepcopy(f["detached"].args[0]).half().to(memory_format=torch.channels_last)
    descriptions["half"] = dict(
        source="detached",
        parameters=run.training.size(low),
        weight_bytes=sum(t.numel() * t.element_size() for t in low.parameters()),
        layout="channels_last",
        gallery="unchanged_float32",
    )

    def encode(x):
        return low(x.half() / 255.0)

    f["half"] = encode


def gather(pin, device):
    start = perf_counter()
    f = compare.authenticate(pin)
    b = run.bindings(f["source"], f["print_ledger"])
    masks, active, printed, _ = data.visual(f["source"])
    assert len(masks) == f["active"] and np.array_equal(active, compare.arrays("detached", "active"))
    observed = torch.tensor(masks, device=device)
    sample = torch.tensor(printed[:32], device=device)
    del masks, printed
    desc = {}
    readers = {}
    checks = {}
    bank = {}
    center = {}
    for arm in ("detached", "qwen"):
        feature, info, verify = run.extract(arm, b, device)
        assert read(run.point(arm))["encoder"] == info
        if verify is not None:
            checks[arm] = verify(sample)
        desc[arm] = info
        readers[arm] = feature
        bank[arm] = torch.tensor(np.array(compare.arrays(arm, "one")), device=device)
        center[arm] = (
            torch.tensor(np.array(compare.arrays(arm, "shift")), device=device)
            if arm == "qwen"
            else None
        )
    features(readers, desc)
    bank["half"] = bank["detached"]
    center["half"] = None
    summary = dict(
        encoders=desc,
        validation=checks,
        device_load_and_validation_seconds=run.kernel.measure(start),
        n=len(observed),
        keys=data.N,
    )
    return observed, readers, bank, center, summary


def test_panel(masks, systems, tag, root):
    n, width = PANELS[tag]
    queries = masks[:n]
    overview = {}
    choices = {}
    order = combos()
    for a, m in order:
        key = a + "_" + m
        start = perf_counter()
        choices[key] = systems[a, m](queries)
        warm = run.kernel.measure(start)
        overview[key] = dict(warm=warm, times=[])
    # Rotate across the six engines rather than timelining one model at a time.
    cycles = []
    for k in range(REPS):
        record = []
        for a, m in order[k:] + order[:k]:
            key = a + "_" + m
            start = perf_counter()
            rows = systems[a, m](queries)
            wall = run.kernel.measure(start)
            assert torch.equal(rows, choices[key])
            overview[key]["times"].append(wall)
            record.append(key)
        cycles.append(record)
    for name, z in overview.items():
        z["median"] = median(z["times"])
        z["per_second"] = n / z["median"]
        run.archive(root, tag + "_" + name, choices[name].cpu().numpy().astype("<i4"))
        z["digest"] = sha(root / (tag + "_" + name + ".npy"))
    print(tag, [(q, round(w["median"] * 1000, 3)) for q, w in overview.items()], flush=True)
    return dict(panel=n, width=width, schedule=cycles, runs=overview)


@torch.inference_mode()
def benchmark(pin, device, root):
    obs, readers, bank, center, summary = gather(pin, device)
    preparation = {}
    timings = {}
    for name, (n, width) in PANELS.items():
        prep = {}
        engines = {}
        for arm, mode in combos():
            torch.cuda.synchronize()
            entering = torch.cuda.memory_allocated()
            start = perf_counter()
            engines[arm, mode] = graph_lookup.Lookup(
                readers[arm], bank[arm], center=center[arm], batch=width, graph=mode == "graph"
            )
            prep[arm + "_" + mode] = dict(
                seconds=run.kernel.measure(start),
                allocated_change=torch.cuda.memory_allocated() - entering,
            )
        preparation[name] = prep
        timings[name] = test_panel(obs, engines, name, root)
        if width == 1:
            del engines
    full = {}
    for arm, mode in combos():
        t = perf_counter()
        positions = engines[arm, mode](obs)
        secs = run.kernel.measure(t)
        assert positions.shape == (len(obs),) and positions.min() >= 0 and positions.max() < data.N
        name = arm + "_" + mode
        run.archive(root, name, positions.cpu().numpy().astype("<i4"))
        full[name] = dict(seconds=secs, digest=sha(root / (name + ".npy")))
        print(name, secs, flush=True)
    return dict(**summary, preparation=preparation, timings=timings, full=full)


def main(pin):
    start = perf_counter()
    run.training.check_limit()
    if FREEZE.exists() or HOME.exists():
        raise FileExistsError(HOME)
    b = binding(pin)
    with run.training.job(0.72) as gpu, TemporaryDirectory(dir=data.HOME) as sandbox:
        root = Path(sandbox) / "answers"
        root.mkdir()
        run.training.only_gpu(gpu)
        a = run.training.energy(gpu.gpus)
        record = benchmark(pin, gpu.device, root)
        e = run.training.energy(gpu.gpus)
        assert b == binding(pin)
        files = {p.name: sha(p) for p in root.iterdir()}
        cost = run.training.resources(start)
        assert (
            len(files) == 18
            and cost["allocated"] < 18 * 2**30
            and cost["wall_seconds"] < 5400
            and not cost["swap"]
        )
        root.rename(HOME)
        write(FREEZE, dict(bindings=b, **record, files=files, cost=cost, energy_mJ=[a, e]))
        print(sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
