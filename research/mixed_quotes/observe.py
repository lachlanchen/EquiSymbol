"""Measure paired attention scores in training only. No changes to the language body."""

import sys
from time import perf_counter
import numpy as np
import torch
from equisymbol.marked_paragraphs import sight
from research.marked_paragraphs import capture, study as old, observe as earlier
from . import study as s, course
from .study import c

CODE = [
    *course.CODE,
    old.R / "observe.py",
    s.R / "observe.py",
    *earlier.emit.CODE,
    c.check(earlier.prior.path("panel"), old.PANEL),
    c.check(earlier.prior.path("shared"), old.SHARED),
]
ARRAY = "products.npy"


def main(pin):
    clock, b = s.begin("observe", *CODE, c.check(s.path("teach"), pin), gpu=True)
    pairs = s.read("teach", pin)
    items = list(s.rows(pairs, course.EXAMPLES))
    panel = earlier.prior.read("panel", old.PANEL)
    assert panel["shared"] == old.SHARED and len(items) == pairs["articles"]
    sizes = [len(item["positions"]) for item in items]
    stops = np.cumsum(sizes)
    started = perf_counter()
    board = earlier.original.earlier.energy.energy()
    net, body, _ = earlier.restore(panel)
    torch.cuda.synchronize()
    loaded = perf_counter() - started
    state = np.full((stops[-1], 2, 2, earlier.WIDTH), np.nan, dtype=np.float32)
    batches = list(earlier.batches(items))
    equal = checks = positions = 0
    for j, which in enumerate(batches):
        tasks = [capture.decode(items[i]["queries"][side]) for i, side in which]
        audit = j % 32 == 0 or j == len(batches) - 1
        features = sight.observe(net, tasks, verify=audit)
        for (i, side), task, record in zip(which, tasks, features, strict=True):
            checks += int(audit)
            positions += len(task.ids)
            lo, hi = stops[i] - sizes[i], stops[i]
            assert np.isnan(state[lo:hi, side]).all()
            state[lo:hi, side] = record.heads.transpose(1, 0, 2)
            if side == 1:
                assert np.array_equal(state[lo:hi, 0, 0], state[lo:hi, 1, 0])
                equal += 1
        if j % 64 == 0:
            print(j, len(batches), flush=True)
    assert equal == len(items) and np.isfinite(state).all()
    assert earlier.training.frozen(body) == panel["body"]
    files = {
        ARRAY: c.install(s.W / ARRAY, lambda f: np.save(f, state, allow_pickle=False))
    }
    s.finish(
        "observe",
        clock,
        b,
        teach=pin,
        board=board,
        files=files,
        loaded=loaded,
        shape=list(state.shape),
        pairs=equal,
        batches=len(batches),
        identical_first=checks,
        positions=positions,
        body=panel["body"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
