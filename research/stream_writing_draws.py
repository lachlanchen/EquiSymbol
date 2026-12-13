"""Image and target identities, matched draw schedules, and resource admission."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time
from contextlib import contextmanager
import numpy as np
import torch
from research.stream_legend import read, sha
from research.stream_writing_faces import PUB
from research.stream_writing_inventory import OLD, training, MORE
from research.stream_brush_data import verified, SOURCES, NUMBER
from research.train_stream_brush import cycles, contrast, jitter, mesh, SINGLE, GROUPS, GROUP
from research.stream_runtime import job

PLAN = "00d37a034aff78a86be6848cfe9ecbac62a40f8161bb5642f938f611ef5e8923"
SMALL = "8743956918cb38837422f464902f9137c588ca53dcfd0ef37541da092531fb54"
SEED = 841035
STEPS = 32768
END = 12288
REPEAT = 64
SHARED = SINGLE - REPEAT
ARMS = ("repeat", "faces", "vision")
SIZES = (128, 64, 48, 32, 64)
BALANCE = 48


def bind(pin, recount):
    if not __debug__ or not pin or not recount:
        raise ValueError("Binding required")
    report = PUB / "replay.json"
    assert sha(PUB / "plan.md") == PLAN and sha(PUB / "dictionary.md") == SMALL
    assert sha(MORE) == pin and sha(report) == recount and read(report)["supplement"] == pin
    assert read(report)["program"] == sha("research/check_stream_writing_inventory.py")
    return dict(plan=PLAN, small=SMALL, training=OLD, supplement=pin, audit=recount)


def stamp(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def inventory(pin):
    labels, old, (a, b) = verified(OLD)
    rows, c = training(pin)
    assert len(a) == NUMBER and len(old) == 488508
    assert len(labels) == 24956 and all(labels[r["label"]] == r["c"] for r in rows)
    assert all(r["i"] == i and r["origin"] == "history" for i, r in enumerate(old[:NUMBER]))
    # Use exactly the order carried in the verified ledgers, never the slots excluded at preparation.
    n = len(old) + len(rows)
    out = np.empty((n, 48, 48), dtype="u1")
    out[:NUMBER] = a
    idx = np.asarray([r["i"] for r in old[NUMBER:]], np.int32) - len(a)
    assert idx.min() >= 0 and idx.max() < len(b)
    np.take(b, idx, axis=0, out=out[NUMBER : len(old)])
    out[len(old) :] = c
    y = np.asarray([r["label"] for r in old] + [r["label"] for r in rows], dtype=np.int64)
    source = np.asarray([r["style"] for r in old] + [-100] * len(rows), dtype=np.int64)
    groups = {k: [] for k in SOURCES}
    for i, r in enumerate(old):
        groups[r["origin"]].append(i)
    assert source[: len(old)].min() >= 0 and source.max() < GROUP
    assert y.min() >= 0 and y.max() < len(labels)
    return out, y, source, {k: np.asarray(v, dtype=np.int32) for k, v in groups.items()}


def paired_indices(y, stop, slots, rng):
    """Uniform index from the old group for each additional image's exact reading."""
    labels = y[:stop]
    ordered = np.argsort(labels, kind="stable").astype(np.int32)
    mass = np.bincount(labels, minlength=int(y.max()) + 1)
    base = np.cumsum(mass, dtype=np.int64) - mass
    q = y[slots]
    if np.any(mass[q] == 0):
        raise ValueError("Unmatched character")
    ids = ordered[base[q] + rng.integers(0, mass[q])]
    assert np.array_equal(labels[ids], q)
    return ids


def schedule(y, groups, n, replace):
    assert sum(SIZES) + BALANCE == SHARED and 0 < n <= STEPS
    stop = sum(map(len, groups.values()))
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    order = np.empty((n, SINGLE + 4 * GROUPS), dtype=np.int32)
    j = 0
    for name, w in zip(SOURCES, SIZES, strict=True):
        order[:, j : j + w] = cycles(rng, groups[name], n * w).reshape(n, w)
        j += w
    weight = np.bincount(y[:stop])[y[:stop]] ** (-0.5)
    order[:, j:SHARED] = rng.choice(stop, size=(n, BALANCE), p=weight / weight.sum())
    slots = cycles(rng, np.arange(stop, len(y)), n * REPEAT).reshape(n, REPEAT)
    repeated = paired_indices(y, stop, slots, rng)
    order[:, SHARED:SINGLE] = slots if replace else repeated
    order[:, SINGLE:] = rng.integers(stop, size=(n, 4 * GROUPS), dtype=np.int32)
    return order


class Draws:
    def __init__(self, pin, method, device):
        if method not in ARMS:
            raise ValueError("Unrecognized draws")
        tiles, y, source, groups = inventory(pin)
        self.classes = 24956
        self.n = len(y)
        order = schedule(y, groups, STEPS, method != "repeat")
        seen = np.bincount(order[:, :SINGLE].reshape(-1), minlength=len(y))
        end = sum(map(len, groups.values()))
        assert seen[:end].min() > 0
        if method == "repeat":
            assert not np.any(seen[end:])
        else:
            assert seen[end:].min() > 0
        self.record = dict(
            tiles=stamp(tiles),
            labels=stamp(y),
            styles=stamp(source),
            order=stamp(order),
            all_labels=stamp(y[order[:, :SINGLE]].astype("<i4")),
            groups=stamp(order[:, SINGLE:]),
            common=stamp(order[:, :SHARED]),
            seen=int((seen > 0).sum()),
            visits=int(seen.sum()),
        )
        self.layout = torch.from_numpy(tiles).to(device)
        self.labels = torch.from_numpy(y).to(device)
        self.style = torch.from_numpy(source).to(device)
        self.order = torch.from_numpy(order).to(device)
        self.grid = mesh(device)
        self.mixed = torch.full((GROUPS,), GROUP, dtype=torch.long, device=device)
        self.mask = torch.full((REPEAT,), -100, dtype=torch.long, device=device)

    def draw(self, i):
        ix = self.order[i]
        x = self.layout[ix].float() / 255
        extras = contrast(x[SINGLE:].view(GROUPS, 4, 48, 48))
        k = torch.cat((self.style[ix[:SHARED]], self.mask, self.mixed))
        q = ix[:SINGLE]
        return jitter(torch.cat((x[:SINGLE], extras))[:, None], self.grid), self.labels[q], k, q


def limits():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[-1].strip("/\n")
    q, d = map(int, (cg / "cpu.max").read_text().split())
    if (
        q > 2 * d
        or int((cg / "memory.max").read_text()) > 16 * 2**30
        or int((cg / "memory.swap.max").read_text()) != 0
    ):
        raise ValueError("Resource mismatch")
    return cg


@contextmanager
def gpu():
    cg = limits()
    with job(0.73) as run:
        assert run.world == 1 and "4090" in torch.cuda.get_device_name()
        yield run, cg
        assert torch.cuda.max_memory_allocated() <= 18 * 2**30


def resources(run, cg, t):
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() <= 18 * 2**30
    return dict(
        seconds=time.perf_counter() - t,
        cpu_seconds=time.process_time(),
        cpu=2,
        invocation=os.environ["INVOCATION_ID"],
        host=int((cg / "memory.peak").read_text()),
        swap=int((cg / "memory.swap.peak").read_text()),
        device=run.usage(),
    )
