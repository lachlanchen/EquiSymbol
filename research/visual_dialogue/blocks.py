"""Exact BF16 activation blocks with authenticated request and answer positions."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import os

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import common as c, learn

STRIDE = 8
EXT = "safetensors"
FIELDS = ("x", "pos", "teacher", "row", "q", "y", "cuts")


def file(first):
    if first < 0 or first % STRIDE:
        raise ValueError("Unaligned batch address")
    return f"{first:04d}.{EXT}"


def key(i, j, tag):
    return f"{i}.{j}.{tag}"


def describe(rows, starts, labels):
    # Concatenated supervision includes the true close. It never includes a PAD.
    cuts = [0]
    y = []
    for answer in labels:
        y.extend(answer)
        cuts.append(len(y))
    return {
        k: torch.tensor(v, dtype=torch.int32)
        for k, v in zip(("row", "q", "y", "cuts"), (rows, starts, y, cuts), strict=True)
    }


def add(tensors, i, j, indices, state):
    x, pos, teacher, starts, labels = state
    if not (
        x.ndim == 3
        and len(x) == len(indices) == len(starts) == len(labels)
        and teacher.shape == x[:, 0].shape
        and pos.shape == (4, *x.shape[:2])
        and pos.dtype == torch.long
        and x.dtype == teacher.dtype == torch.bfloat16
    ):
        raise ValueError("Invalid activation boundary")
    parts = describe(indices, starts, labels)
    # The batch and its teacher may be noncontiguous views.
    for k, t in (("x", x), ("pos", pos), ("teacher", teacher)):
        parts[k] = t.detach().to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
    for k, t in parts.items():
        name = key(i, j, k)
        if name in tensors:
            raise ValueError("Repeated batch")
        tensors[name] = t


def manifest(start, steps):
    return c.digest(c.orjson.dumps((start, steps)))


def export(path, tensors, start, steps):
    check_set(tensors.keys(), start, steps)
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "staging"
        save_file(tensors, tmp, metadata={"sequence": manifest(start, steps)})
        with tmp.open("rb") as src:
            os.fsync(src.fileno())
        os.link(tmp, path)
    return {
        "first": start,
        "steps": len(steps),
        "bytes": path.stat().st_size,
        "sha256": c.sha(path),
        "sequence": manifest(start, steps),
    }


def check_set(names, start, steps):
    if set(names) != {
        key(t, j, tag)
        for t, groups in enumerate(steps, start)
        for j in range(len(groups))
        for tag in FIELDS
    }:
        raise ValueError("Incomplete or repeated activation record")


@contextmanager
def reader(path, receipt, start, steps):
    if (
        receipt["first"] != start
        or receipt["steps"] != len(steps)
        or receipt["bytes"] != Path(path).stat().st_size
        or receipt["sequence"] != manifest(start, steps)
    ):
        raise ValueError("Wrong block address or order")
    with safe_open(
        c.check(path, receipt["sha256"]), framework="pt", device="cpu"
    ) as fd:
        check_set(fd.keys(), start, steps)
        if fd.metadata() != {"sequence": receipt["sequence"]}:
            raise ValueError("Corrupt sequence key")
        yield fd


def fetch(fd, data, t, j, group, device, width):
    samples = [data[i] for i in group]
    q = [len(x["student"]["ids"]) for x in samples]
    y = [x["y"] for x in samples]

    def get(tag):
        return fd.get_tensor(key(t, j, tag))

    for k, v in describe(group, q, y).items():
        actual = get(k)
        if actual.dtype != v.dtype or not torch.equal(actual, v):
            raise ValueError("Answer or request changed since activation extraction")
    x, pos, teacher = get("x"), get("pos"), get("teacher")
    want = (len(q), learn.size(samples).width)
    if not (
        x.shape == (*want, width)
        and pos.shape == (4, *want)
        and teacher.shape == (len(q), width)
        and x.dtype == teacher.dtype == torch.bfloat16
        and pos.dtype == torch.long
    ):
        raise ValueError("Activation dimensions or dtype changed")
    return x.to(device), pos.to(device), teacher.to(device), q, y
