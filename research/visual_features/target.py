"""Extract visual feature targets from the fixed shared reader once per training line."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from equisymbol import visual_features as net
from research.glyph_context import train as fitted
from research.glyph_law.inputs import bounds
from research.line_eye import train as old
from research.line_context import reprint
from research.stream_legend import sha, read, write
from . import coverage as c, learning as task

PUBLIC = c.PUBLIC
PRIVATE = c.PRIVATE
OUT = PUBLIC / "target.json"
DIR = PRIVATE / "target"
SOURCE = "cfa1b5d2b6fc76595aa3d5adcd5f77010c923859c246ab71ea69026f1110b486"
CODE = sorted(
    set(
        [
            *old.BIND,
            "equisymbol/context_reader.py",
            "equisymbol/visual_features.py",
            "equisymbol/optics.py",
            "equisymbol/lines.py",
            "research/glyph_law/inputs.py",
            "research/glyph_context/train.py",
            "radial/stream_typebank.py",
            "radial/stream_unlabelled_reader.py",
            "radial/stream_reading_pixels.py",
            "radial/stream_visual_encoder.py",
            "radial/ilm/line_boxes.py",
            "research/visual_features/target.py",
            "research/visual_features/learning.py",
        ]
    )
)
N = old.N
CAP = c.m.CAP
D = c.m.WIDTH
ROWS = N * CAP
FILES = ("space.safetensors", "context.f16")


def bind(plan, coverage, check, history):
    if not __debug__ or plan != c.PROTOCOL or coverage != SOURCE or sha(c.PLAN) != SOURCE:
        raise ValueError("Need signed selection and reference pages")
    assert read(c.PLAN)["bindings"] == c.sources(plan)
    record, path = fitted.paths("shared")
    assert check == sha(fitted.TRIAL) and history == sha(record)
    state = read(record)
    weights = sha(path / "weights.safetensors")
    assert (
        state["job"]["arm"] == "shared"
        and state["weights"] == weights
        and state["job"]["trial"] == check
    )
    assert state["step"] == state["job"]["total"]
    return dict(
        training=c.PROTOCOL,
        coverage=SOURCE,
        trial=check,
        reader=history,
        weights=weights,
        epoch=task.PASSES,
        code={p: sha(p) for p in CODE},
    )


def materials(pin):
    coverage = c.verify(pin)
    assert c.m.verify(old.TRAIN)["rows"] == N
    assert reprint.verify(c.ALTERNATE)["rows"] == N
    return coverage["coverage"]["rows"]


def inspect(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Need independent visual targets")
    item = read(OUT)
    b = item["bindings"]
    assert b == bind(c.PROTOCOL, SOURCE, b["trial"], b["reader"])
    assert {k: sha(DIR / k) for k in FILES} == item["files"]
    return item


def guard(t):
    r = old.resources(t)
    if (
        r["wall_seconds"] >= 7200
        or r["allocated"] >= 19 * 2**30
        or r["cgroup_peak"] > 20 * 2**30
        or r["swap"]
    ):
        raise RuntimeError("Training resource limit reached", r)
    return r


def raw_labels():
    return np.memmap(c.m.STORE / "labels.u16", mode="c", dtype="<u2", shape=(N, CAP))


def fingerprint(data):
    return sha256(memoryview(data).cast("B")).hexdigest()


def build(file, reader, device):
    start = perf_counter()
    space = net.Space.build(reader)
    torch.cuda.synchronize()
    ready = perf_counter()
    assert len(space.register) == 28534 and space.slots[0] == 0
    labels = raw_labels()
    mapping = space.labels.cpu().numpy()
    aligned, swapped, cls, counts = task.batch_addresses(labels, mapping)
    assert counts["sites"] == read(c.PLAN)["coverage"]["original"]
    meta = dict(
        **space.memory(),
        raw_aliases=len(space.register) - len({(g.width, g.height, g.rgba) for g in space.register}),
        shape_classes=counts,
        aligned=fingerprint(aligned),
        swapped=fingerprint(swapped),
        observations=fingerprint(space.observations.cpu().numpy()),
        features=fingerprint(space.keys.cpu().numpy()),
    )
    save_file(
        dict(labels=space.labels.cpu(), slots=space.slots.cpu(), features=space.keys.cpu()),
        str(file / FILES[0]),
    )
    target = torch.empty((len(cls), net.KEY), device=device, dtype=torch.float32)
    target_index = torch.as_tensor(aligned, device=device)
    lab = torch.as_tensor(labels.astype(np.int32), device=device)
    batch = 384
    for i in range(0, N, batch):
        ids = lab[i : i + batch]
        state = task.clean_state(reader.layer.encoder, space.observations, ids)
        actual = target_index[i : i + batch]
        occupied = ids > 1
        target[actual[occupied].long() - 1] = state[occupied].float()
        if i == 0:
            assert torch.allclose(
                state[:2],
                task.clean_state(reader.layer.encoder, space.observations, ids[:2]),
                rtol=0.002,
                atol=0.0002,
            )
        if i and i % (batch * 100) == 0:
            print("teacher", i, N, flush=True)
    torch.cuda.synchronize()
    completed = perf_counter()
    centered, cost = task.centered(target, torch.as_tensor(cls, device=device), len(space.slots))
    assert cost["informative"] > 0 and not centered[0].any()
    # Reconstruct two independent single-class averages from the dense values.
    controls = []
    for k in dict.fromkeys([int(cls[0]), int(cls[-1]), int(np.bincount(cls).argmax())]):
        sites = torch.as_tensor(np.flatnonzero(cls == k), device=device)
        observed = target.index_select(0, sites)
        residual = observed - observed.double().mean(0).float()
        measured = torch.nn.functional.normalize(residual, dim=-1, eps=1.0e-6)
        expected = torch.where((residual.norm(dim=-1) > 1.0e-6)[:, None], measured, 0.0)
        error = float((expected - centered[1 + sites].float()).abs().max())
        assert error < 0.0005
        controls.append(dict(population=len(sites), max_error=error))
    centered.cpu().numpy().astype("<f2", copy=False).tofile(file / FILES[1])
    del target, centered
    done = perf_counter()
    return dict(
        space=meta,
        variation=cost,
        checks=controls,
        lookup_seconds=ready - start,
        teacher_seconds=completed - ready,
        center_seconds=done - completed,
    )


@torch.no_grad()
def main(*tokens):
    t = perf_counter()
    bounds(20, True)
    if DIR.exists() or OUT.exists():
        raise FileExistsError("Retain original targets")
    b = bind(*tokens)
    materials(SOURCE)
    with old.job(0.68) as run, TemporaryDirectory(dir=PRIVATE) as tmp:
        assert run.world == 1
        before = old.energy(run.gpus)
        device = run.device
        reader = fitted.restore("shared", b["reader"], b["trial"], device)
        path = Path(tmp) / "targets"
        path.mkdir()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        result = build(path, reader, device)
        torch.cuda.synchronize()
        pins = {k: sha(path / k) for k in FILES}
        assert b == bind(*tokens)
        result.update(
            bindings=b,
            files=pins,
            invocation=os.environ.get("INVOCATION_ID"),
            board=[before, old.energy(run.gpus)],
            cost=guard(t),
        )
        path.rename(DIR)
        write(OUT, result)
        print("terminal", result["space"]["shape_classes"], result["cost"], sha(OUT), flush=True)


def restore(doc, device):
    params = load_file(str(DIR / FILES[0]), device="cpu")
    labels = raw_labels()
    mapper = params["labels"].numpy()
    direct, moved, kinds, groups = task.batch_addresses(labels, mapper)
    summary = doc["space"]
    assert groups == summary["shape_classes"]
    assert fingerprint(direct) == summary["aligned"] and fingerprint(moved) == summary["swapped"]
    assert fingerprint(params["features"].numpy()) == summary["features"]
    n = groups["sites"]
    x = np.memmap(DIR / FILES[1], mode="c", dtype="<f2")
    assert x.size == (n + 1) * net.KEY
    context = torch.from_numpy(x.reshape(n + 1, net.KEY)).to(device)
    weights = np.bincount(
        mapper[labels[labels > 0].astype(np.int64) - 1], minlength=len(params["slots"])
    )
    bank = task.Alternatives.build(
        params["features"].to(device),
        params["labels"].to(device),
        torch.as_tensor(weights, device=device),
    )
    return bank, context, direct, moved


if __name__ == "__main__":
    main(*sys.argv[1:])
