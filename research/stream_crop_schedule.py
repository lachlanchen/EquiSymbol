"""An identical observation schedule for two parameter-matched recognizers."""

from __future__ import annotations
from hashlib import sha256
import numpy as np
from research import stream_crop_material as m
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read

SEED = 432773
EPOCHS = 6
WIDTH = 192
BATCH = 16
HERE = "research/stream_crop_schedule.py"
VALID = m.PUBLIC / "print-replay.json"


def roster(prep):
    return list(load_rows(m.FOLDER / "addresses.jsonl.gz", prep["files"]["addresses.jsonl.gz"]))


def windows(roster, split):
    if split not in ("fit", "validation"):
        raise ValueError("Invalid crop cohort")
    cuts = []
    for r in roster:
        if r["partition"] != split:
            continue
        for off in range(0, r["n"], WIDTH):
            cuts.append((r["offset"] + off, min(WIDTH, r["n"] - off)))
    return np.array(cuts, dtype=np.int64)


def epochs(v):
    rng = np.random.default_rng(SEED)
    for i in range(EPOCHS):
        ids = rng.permutation(len(v))
        for k in range(0, len(ids), BATCH):
            yield i, ids[k : k + BATCH]


def trace(h, epoch, ids):
    h.update(np.asarray((epoch, len(ids)), dtype="<u4").tobytes())
    h.update(ids.astype("<u4").tobytes())


def contract(prep):
    rows = roster(prep)
    x, y = (windows(rows, k) for k in ("fit", "validation"))
    h = sha256()
    times = np.zeros(len(x), "i4")
    n = 0
    for epoch, ids in epochs(x):
        n += 1
        trace(h, epoch, ids)
        assert len(ids) == len(set(ids))
        times[ids] += 1
    assert (times == EPOCHS).all()
    assert (
        x[:, 1].sum() == prep["partitions"]["fit"] and y[:, 1].sum() == prep["partitions"]["validation"]
    )
    return dict(
        order=h.hexdigest(),
        epochs=EPOCHS,
        supervised=EPOCHS * int(x[:, 1].sum()),
        updates=n,
        fit=len(x),
        validation=len(y),
        padded=len(x) * EPOCHS * WIDTH,
        batch=BATCH,
        width=WIDTH,
        seed=SEED,
    )


def verify(pin, *, skip_images=False):
    if not pin or sha(VALID) != pin:
        raise ValueError("Require the independent schedule receipt")
    v = read(VALID)
    prep = m.confirmed(v["print"], skip_images=skip_images)
    assert v["schedule"] == sha(HERE) and v["rule"] == contract(prep)
    return prep, v
