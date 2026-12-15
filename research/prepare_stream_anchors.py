"""Derive anchor measurements once from the original training-only physical addresses."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys
import numpy as np

from radial import stream_anchor_field as operator
from research import train_stream_parallel as source
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PUBLIC = Path("evidence/stream-v1/page-encoder/glance/anchors/")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/anchors/")
DATA = PUBLIC / "measurements.json"
CACHE = PRIVATE / "crossings"
SCHEDULE = "28fa04b26a6ad2345bcd5f046d276c1900c61b6ae5b2f0236564f483473f4609"
FIXED = "6adc6b6f2c776ab8c4d6eb54215a50fd3e0edd586e269aaa4a1ea0e1f852a323"
CODE = (
    "research/prepare_stream_anchors.py",
    "radial/stream_anchor_field.py",
    "radial/stream_anchor_field.cpp",
    "tests/test_stream_anchor_field.py",
)
TYPES = ("legacy", "paired")


def bindings():
    if (
        not __debug__
        or sha(PUBLIC / "design.md") != operator.DESIGN
        or sha(source.REG) != FIXED
        or sha(source.plan.REPORT) != SCHEDULE
    ):
        raise ValueError("Original signed inputs required")
    assert read(source.REG)["compiled"] == SCHEDULE
    return {k: sha(k) for k in CODE}


def tables():
    material = source.data.material
    material.verify(source.data.SOURCE)
    meta = source.plan.verify(SCHEDULE)
    roster, keys, _, _, _ = material.rows()
    keys = np.asarray(keys)
    assert keys.ndim == 1
    paired = source.plan.STORE
    other = np.fromfile(paired / "roster", source.plan.INDEX)
    idx = np.fromfile(paired / "index", "<u2")
    assert source.plan.order(roster, other)[1] == meta["curriculum"]
    yield TYPES[0], roster, keys
    yield TYPES[1], other, idx


def compute(path, name, rows, keys):
    start = perf_counter()
    before = sha256()
    h = sha256()
    n = total = omitted = score = next_at = 0
    std = np.zeros(3, dtype="i8")
    losses = std.copy()
    size = [0, 0]
    with open(path, "xb", buffering=2**20) as output:
        for j, r in enumerate(rows):
            m, k, at = (int(r[v]) for v in ("question", "page", "keys"))
            x = keys[at : at + m + k]
            assert at == next_at and len(x) == m + k and x.min() >= 1
            next_at = at + m + k
            before.update(x.tobytes())
            if name == TYPES[0] and int(r["task"]) != 0:
                # The original archive also contains Chinese pages which are
                # absent in the More schedule. Reserve their offsets only.
                z = bytes(operator.COLS * (m + k))
                omitted += 1
            else:
                hxy = operator.field(x, m)
                assert np.all(hxy[:, :, 3:5] <= hxy[:, :, 5:7])
                a = hxy[:, :, 3:5]
                std += (a > 0).sum(axis=(0, 2))
                losses += (a < hxy[:, :, 5:7]).sum(axis=(0, 2))
                score += m * k
                size[0] += m
                size[1] += k
                z = bytes(operator.COLS * m) + operator.encode(hxy).tobytes()
                n += 1
            output.write(z)
            h.update(z)
            total += len(z)
            if (j + 1) % 10000 == 0:
                print(name, j + 1, len(rows), round(perf_counter() - start, 2), flush=True)
    assert n == (57820 if name == TYPES[0] else 60292)
    assert total == next_at * operator.COLS == len(keys) * operator.COLS == path.stat().st_size
    assert sha(path) == h.hexdigest()
    return dict(
        sha256=h.hexdigest(),
        keys=before.hexdigest(),
        bytes=total,
        rows=len(rows),
        admitted=n,
        excluded=omitted,
        active_question=size[0],
        active_page=size[1],
        matrix_positions=score,
        nonempty_ordered=std.tolist(),
        strictly_below_unrestricted=losses.tolist(),
        seconds=perf_counter() - start,
    )


def verify(pin):
    if not pin or sha(DATA) != pin:
        raise ValueError("Missing visual field seal")
    meta = read(DATA)
    assert meta["binding"] == bindings()
    for k in TYPES:
        assert sha(CACHE / k) == meta["tables"][k]["sha256"]
    return meta


def main(pin):
    if pin != operator.DESIGN or DATA.exists() or CACHE.exists():
        raise ValueError("Require planned first preparation")
    start = perf_counter()
    cg = cpu()
    dependencies = bindings()
    PRIVATE.mkdir(exist_ok=True, parents=True)
    _, digest, bytecount = operator.compiled()
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        stage = Path(tmp) / "fields"
        stage.mkdir()
        record = {k: compute(stage / k, k, rows, keys) for k, rows, keys in tables()}
        assert bindings() == dependencies
        costs = receipt(cg, start)
        assert costs["swap_bytes"] == 0 and costs["seconds"] < 3600
        stage.rename(CACHE)
        write(
            DATA,
            dict(
                plan=pin,
                schedule=SCHEDULE,
                training=FIXED,
                binding=dependencies,
                engine=digest,
                code_bytes=bytecount,
                tables=record,
                cost=costs,
            ),
        )
        print("measured", sha(DATA), costs, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
