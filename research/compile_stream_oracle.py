"""Compile 32 learned blocks per optical identity. Access training directions only."""

from __future__ import annotations
from pathlib import Path
import resource
import time
import os
import sys
import numpy as np
from radial.stream_sign_index import (
    BlockHead,
    unit,
    balanced,
    address,
    SIZE,
    DIM,
    WIDTH,
    GROUPS,
    READINGS,
    PREFIX,
)
from research import train_stream_oracle as study
from research.stream_legend import read, sha

work = study.work
RESULT = work.PUBLIC / "codes.json"
SPLIT = study.base.data.LOCAL
STEPS = 24
BIND = [
    "radial/stream_sign_index.py",
    "research/compile_stream_oracle.py",
    "research/train_stream_oracle.py",
    "research/stream_oracle_fit.py",
]


def path(tag):
    if tag not in work.TAGS:
        raise ValueError(tag)
    return work.LOCAL / (tag + ".q4")


def mapping():
    # The full classifier has print-only entries. Keep the earlier identity order, independent of character codes.
    study.base.data.verify(study.base.INPUT)
    addresses = np.load(SPLIT / "full-mapping.npy")
    with np.load(SPLIT / "bank.npz") as z:
        slots = z["classes"]
    take = {int(v): i for i, v in enumerate(addresses)}
    idx = np.array([take[int(k)] for k in slots], np.int32)
    if len(idx) != READINGS or len(set(idx)) != READINGS or not np.array_equal(addresses[idx], slots):
        raise ValueError("inconsistent identity order")
    return idx, slots


def directions(tag, idx):
    source = np.load(work.files(tag)[2], allow_pickle=False)
    if source.dtype != np.float32 or source.shape != (13331, DIM):
        raise ValueError("wrong table")
    return unit(source[idx])


def nearest(x, c):
    return (np.einsum("ij,ij->i", c, c)[None, :] - 2 * x @ c.T).argmin(1)


def partition(x, init, steps):
    c = x[init].copy()
    for _ in range(steps):
        labels = nearest(x, c)
        n = np.bincount(labels, minlength=len(c))
        active = n > 0
        for col in range(x.shape[1]):
            total = np.bincount(labels, x[:, col], minlength=len(c))
            c[active, col] = total[active] / n[active]
    # A rounded centroid can change a tie. Use the transmitted values to assign addresses.
    c = c.astype("<f4")
    return c, nearest(x, c.astype(np.float64)).astype(np.uint8)


def compile_blocks(features, steps=STEPS, seed=20261214):
    x = unit(features)
    if len(x) < SIZE:
        raise ValueError("need at least one full alphabet")
    rng = np.random.default_rng(seed)
    c = np.empty((GROUPS, SIZE, WIDTH), "<f4")
    addresses = np.empty((len(x), GROUPS), np.uint8)
    for i, v in enumerate(x.reshape(-1, GROUPS, WIDTH).transpose(1, 0, 2)):
        initial = rng.choice(len(x), size=SIZE, replace=False)
        c[i], addresses[:, i] = partition(np.ascontiguousarray(v), initial, steps)
    return c.tobytes() + addresses.tobytes()


def replay(blob, features):
    table = BlockHead(blob)
    z = table.codes.flatten()
    for i in range(0, len(z), 4096):
        letters = z[i : i + 4096]
        out, d = address(balanced(letters))
        if d.any() or not np.array_equal(out, letters):
            raise ValueError("address mismatch")
    exact = table.dense()
    drift = float(np.abs(exact[:32] @ exact.T - table.scores(exact[:32])).max())
    if drift >= 2e-12:
        raise ValueError("cosine mismatch")
    delta = np.linalg.norm(unit(features) - exact, axis=1)
    return dict(
        rows=len(delta),
        walsh_addresses=len(z),
        centroid_bytes=PREFIX,
        address_bytes=z.nbytes,
        median_error=float(np.median(delta)),
        largest_error=float(delta.max()),
        lookup_drift=drift,
        derived_norm_bytes=table.norm.nbytes,
        parameters=GROUPS * SIZE * WIDTH,
        dense_bytes=int(features.size * 4),
        fitted_bytes=len(blob),
    )


def verify(pin):
    if not pin or sha(RESULT) != pin:
        raise ValueError("unverified compiler output")
    r = read(RESULT)
    study.matched(r["inputs"])
    for filename, digest in r["bindings"].items():
        if sha(filename) != digest:
            raise ValueError("changed compiler")
    for tag in work.TAGS:
        if sha(path(tag)) != r["reports"][tag]["sha256"]:
            raise ValueError("changed codes")
    return r


def main(pins):
    start = time.perf_counter()
    inputs = dict(zip(work.TAGS, pins, strict=True))
    if RESULT.exists():
        raise FileExistsError(RESULT)
    study.matched(inputs)
    os.umask(0o077)
    index, _ = mapping()
    results = {}
    for t in work.TAGS:
        a = time.perf_counter()
        x = directions(t, index)
        blob = compile_blocks(x)
        b = time.perf_counter()
        checked = replay(blob, x)
        temp = path(t).with_suffix(".part")
        temp.write_bytes(blob)
        os.replace(temp, path(t))
        results[t] = dict(
            sha256=sha(path(t)), fit_seconds=b - a, total_seconds=time.perf_counter() - a, **checked
        )
        print(t, results[t], flush=True)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    if int((cg / "memory.swap.max").read_text()) != 0:
        raise RuntimeError("disable swap")
    work.publish(
        RESULT,
        dict(
            inputs=inputs,
            bindings={k: sha(k) for k in BIND},
            reports=results,
            seed=20261214,
            iterations=STEPS,
            elapsed=time.perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            swap=int((cg / "memory.swap.peak").read_text()),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
