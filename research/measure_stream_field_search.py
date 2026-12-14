"""Read-only timing and full output agreement on three frozen physical streams."""

from __future__ import annotations
from contextlib import nullcontext
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import sys
import platform
import os
import subprocess

import numpy as np
import torch
from research import emit_stream_frequency_code as old, emit_stream_tail as recent
from research.stream_legend import sha, write
from research.stream_runtime import job
from radial.stream_picture_check import unpack
from radial import (
    stream_field_search as field,
    stream_small_print as small,
    stream_printed_fill as dense,
)

START = perf_counter()
OUT = old.OUT.parent / "search"
REG = "5f7b84f1c6ba388946fea6069c19dc4f82f1adfcf276d53347ae991ddb74fe98"
ARCHIVES = (
    "ff85ea8786e213b853c26187cfd9fd737241763478ab5d436ccee012fd3fcd75",
    "88224e5e7fd4a6986c4a875f96651237dd11774b828b9b38e7fd6d6a2134e2c8",
)
RESULTS = {
    old.OUT.with_name("result.json"): "ccf04bf1cc041b5629b133e15e4d84b361b6bf9cee4a2a849573857b061d174f",
    recent.OUT.with_name(
        "result.json"
    ): "5c022c59fa7435d7d055a533482dea610c8f67ebdc4bba3fd51417c91bf2b288",
}
DENSE = "87904df9e7125aa780c67b72cfe16d60cd6ed55de8fd062eb21cdf24ef0454ef"
CURRENT = [
    "research/measure_stream_field_search.py",
    "radial/stream_field_search.py",
    "radial/cpu/stream_field.cpp",
    "radial/stream_field_cuda.py",
    "radial/stream_small_print.py",
    "radial/stream_impressions.py",
    "radial/stream_frequency_code.py",
    "radial/stream_printed_fill.py",
    "tests/test_stream_field_search.py",
    "tests/test_stream_field_cuda.py",
    "research/formal/StreamFieldSearch.lean",
    "evidence/stream-v1/theory/field-search.json",
]
L = 2048
P = field.BASE
N = field.SIZE
D = 4 * P + L
CHUNK = 128


def admitted(mode):
    if mode not in ("cpu", "cuda") or not __debug__ or sha(OUT / "design.md") != REG:
        raise ValueError("Require registered selection comparison")
    for f, h in RESULTS.items():
        assert sha(f) == h
    # Original accessors verify all byte counts, digests, fits and rosters.
    first = old.authenticate(ARCHIVES[0])
    others = recent.authenticated(ARCHIVES[1])
    assert set(others["observations"]) == {"natural", "targeted"}
    return dict(
        rules=REG,
        first=ARCHIVES[0],
        later=ARCHIVES[1],
        results=[*RESULTS.values()],
        dense=DENSE,
        small=small.DECISION,
        files={f: sha(f) for f in CURRENT},
        tables={"first": first["files"], **{k: v["files"] for k, v in others["observations"].items()}},
    )


def digest(x):
    return sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


def captured(path, need_raw=False):
    with np.load(path / "readings.npz", allow_pickle=False) as ledger, ZipFile(
        path / "drawings.zip"
    ) as z:
        ids = ledger["ids"].tolist()

        def sheets(arm):
            return torch.cat([unpack(z.read(f"{arm}/{i}.png")).reshape(-1, 256) for i in ids])

        expected = sheets("frequent")
        raw = sheets("raw") if need_raw else None
        label = [torch.from_numpy(ledger["frequent_" + k].ravel()) for k in ("address", "tie", "peak")]
    scores = torch.from_numpy(np.fromfile(path / "frequent.bin", dtype="<f4").reshape(-1, D))
    assert len(scores) == len(expected) and all(len(v) == len(scores) for v in label)
    return scores, label, expected, raw


def reference(x, assigned):
    # Expand independently of the native combine method.
    i = torch.arange(N, device=x.device)
    a, b = i // P, i % P
    table = x.index_select(1, a)
    for field_ids in (b + P, (a + b) % P + 2 * P, (a + 2 * b) % P + 3 * P):
        table = table + x.index_select(1, field_ids)
    table[:, assigned.long()] = x[:, 4 * P :]
    values, ids = table.max(1)
    return ids, (table == values.unsqueeze(1)).sum(1), values


def fixture(lookup, assigned, device):
    rng = torch.Generator().manual_seed(8123415)
    x = torch.randn(160, D, generator=rng)
    x[48:96].round_()
    x[96:112].zero_()
    x[112:128, 4 * P :] = 1e15
    used = set(assigned.tolist())
    place = next(j for j in reversed(range(N)) if j not in used)
    assert place > 0
    # Include cancellation, a direct tie, underflow, and an overridden maximum.
    for j, addr in enumerate([place, assigned[0].item()]):
        a, b = divmod(addr, P)
        rows = x[128 + 16 * j : 144 + 16 * j]
        rows.fill_(-(2.0**26))
        for i, k in enumerate((a, b, (a + b) % P, (a + 2 * b) % P)):
            rows[:, i * P + k] = (2.0**24, 1.0, -(2.0**24), 2.0**-140)[i]
        rows[:, 4 * P] = 0.0
        rows[0:8, 4 * P + 1] = 2.0**-140
    x = x.to(device)
    a, n, y = reference(x, assigned)
    for name, func in runners(lookup, assigned).items():
        report = func(x)
        assert torch.equal(report.indices, a), name
        assert torch.equal(report.selection[:, 1], n), name
        assert torch.equal(report.scores[:, 0], y), name
        assert (report.scores[:, 1] < y).all(), name
        print("fixture", name, len(x), flush=True)
    return dict(checked=len(x), assignments=digest(a), scores=digest(y), ties=digest(n))


def runners(lookup, assigned):
    if lookup is None:
        return {"pairs": lambda x: field.cpu(x, assigned)}
    return {"fused": lambda x: lookup(x, False), "bound": lambda x: lookup(x, True)}


def compare(run, data, model, bank, dev):
    scores, label, ink, _ = data
    batches = {name: [] for name in run}
    for offset in range(0, len(scores), CHUNK):
        sl = slice(offset, offset + CHUNK)
        x = scores[sl].to(dev)
        addr, ties, top = [a[sl].to(dev) for a in label]
        expanded = model.combine(x)
        v, i = expanded.max(1)
        assert torch.equal(i, addr) and torch.equal(v, top)
        assert torch.equal((expanded == top[:, None]).sum(1), ties)
        for name, func in run.items():
            r = func(x)
            assert torch.equal(r.indices, addr) and torch.equal(r.scores[:, 0], top)
            assert torch.equal(r.selection[:, 1], ties) and torch.equal(r.gather(bank).cpu(), ink[sl])
            assert torch.all((r.selection[:, 2] >= L) & (r.selection[:, 2] <= N))
            assert torch.all((r.selection[:, 3] == P) == (r.selection[:, 2] == N))
            assert torch.all(r.scores[:, 1] < top)
            batches[name].append((r.selection.cpu(), r.scores.cpu()))
    result = {}
    for name, values in batches.items():
        sel, y = [torch.cat(t) for t in zip(*values)]
        width = sel[:, 3]
        diff = (y[:, 0].double() - y[:, 1].double())[width != P]
        assert digest(y[:, 0]) == digest(label[2])
        assert digest(sel[:, 0]) == digest(label[0])
        assert digest(sel[:, 1]) == digest(label[1])
        result[name] = dict(
            rows=len(y),
            ties=int((sel[:, 1] > 1).sum()),
            selection_sha256=digest(sel),
            bounds_sha256=digest(y),
            pictures_sha256=digest(ink),
            addresses_sha256=digest(sel[:, 0]),
            peaks_sha256=digest(y[:, 0]),
            multiplicities_sha256=digest(sel[:, 1]),
            evaluated=float(sel[:, 2].double().mean()),
            all=int((width == P).sum()),
            exits=dict(sorted(Counter(width.tolist()).items())),
            min_strict_gap=float(diff.min()) if len(diff) else None,
        )
    return result


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return perf_counter()


def clocks(batch, sample, fast, model, large, tiles, dev):
    # Keep all inputs, weights and both search maps resident. Return pictures.
    parts = sample.split(batch)

    def optimized(x, op):
        raw = model.components(model.features_of(x)).float()
        return op(raw).indices

    routes = {"dense": lambda x: large(x).argmax(1), "frequency": lambda x: model(x).argmax(1)}
    for key, op in fast.items():
        routes[key] = lambda x, op=op: optimized(x, op)

    def run(name):
        op = routes[name]
        return torch.cat([tiles.index_select(0, op(x)) for x in parts])

    timings, records = [], {}
    for r in range(6):
        ts = {}
        names = list(routes)
        if r % 2:
            names.reverse()
        shift = (r // 2) % len(names)
        for name in names[shift:] + names[:shift]:
            begin = sync(dev)
            actual = run(name)
            ts[name] = sync(dev) - begin
            if r == 0:
                records[name] = actual
            else:
                assert torch.equal(actual, records[name])
        assert all(torch.equal(records["frequency"], records[name]) for name in fast)
        timings.append(ts)
        print(batch, r, ts, flush=True)
    seconds = {k: median(row[k] for row in timings[1:]) for k in routes}
    return dict(
        batch=batch,
        count=len(sample),
        pixels_sha256={k: digest(x) for k, x in records.items()},
        initial=timings[0],
        seconds=timings[1:],
        median=seconds,
        eligible={k: seconds[k] <= 0.8 * seconds["frequency"] for k in fast},
        speedup={k: seconds["frequency"] / seconds[k] for k in fast},
        dense_speedup={k: seconds["dense"] / seconds[k] for k in fast},
    )


def usage(dev):
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    resource = dict(
        seconds=perf_counter() - START,
        user_cpu=__import__("time").process_time(),
        host_limit=int((cg / "memory.max").read_text()),
        host_peak=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
        quota=(cg / "cpu.max").read_text().strip(),
        invocation=os.environ["INVOCATION_ID"],
    )
    assert resource["seconds"] < 2700 and not resource["swap"]
    c, period = map(int, resource["quota"].split())
    assert (c / period) <= (2 if dev.type == "cuda" else 1)
    assert resource["host_peak"] <= resource["host_limit"] <= (12 if dev.type == "cuda" else 5) * 2**30
    if dev.type == "cuda":
        resource.update(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name(),
        )
        assert resource["allocated"] <= 18 * 2**30
    return resource


@torch.inference_mode()
def main(mode):
    dest = OUT / (mode + ".json")
    if dest.exists():
        raise FileExistsError("Existing measurement")
    torch.set_num_threads(1)
    metadata = dict(
        torch=str(torch.__version__), python=platform.python_version(), threads=torch.get_num_threads()
    )
    with job(0.73) if mode == "cuda" else nullcontext() as owner:
        pins = admitted(mode)
        if mode == "cuda":
            assert owner.gpus == (0,)
        dev = owner.device if owner else torch.device("cpu")
        start = sync(dev)
        small_print = small.load_printer(device=dev)
        full = dense.load_printer(DENSE, device=dev)
        assert torch.equal(small_print.pictures.tiles, full.pictures.tiles)
        assert full.model.mode == "dense" and small_print.model.mode == "allocated"
        m = small_print.model
        assigned = m.direct.int()
        assert assigned.numel() == L
        metadata["restore"] = sync(dev) - start
        lookup = None
        if dev.type == "cuda":
            import triton
            from radial.stream_field_cuda import CudaSearch

            start = sync(dev)
            lookup = CudaSearch(assigned)
            metadata.update(
                triton=triton.__version__, cuda=str(torch.version.cuda), index=sync(dev) - start
            )
        else:
            metadata.update(
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
            )
            start = sync(dev)
            _, dll = field.native()
            metadata.update(compile=sync(dev) - start, object_sha256=dll)
        methods = runners(lookup, assigned)
        x = torch.zeros(2, D, device=dev)
        metadata["first_call"] = {}
        for k, op in methods.items():
            start = sync(dev)
            tmp = op(x)
            metadata["first_call"][k] = sync(dev) - start
            assert torch.all(tmp.selection[:, 1] == N)
        synthetic = fixture(lookup, assigned, dev)
        layouts = {
            "first": old.DIR,
            "natural": recent.DIR / "natural",
            "targeted": recent.DIR / "targeted",
        }
        checks = {}
        for name, folder in layouts.items():
            data = captured(folder, name == "first")
            if name == "first":
                sample = data[-1][:2048].clone().to(dev)
            assert len(data[0]) == (21184 if name == "first" else 21408)
            checks[name] = compare(methods, data, m, small_print.pictures, dev)
            print(name, checks[name], flush=True)
            del data
        timing = [
            clocks(b, sample, methods, m, full.model, small_print.pictures.tiles, dev) for b in (128, 1)
        ]
        assert pins == admitted(mode)
        cost = usage(dev)
        write(
            dest,
            dict(
                pins=pins,
                device=mode,
                replay=checks,
                sample_sha256=digest(sample),
                setup=metadata,
                fixture=synthetic,
                clocks=timing,
                cost=cost,
            ),
        )
        print(dest, sha(dest), cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
