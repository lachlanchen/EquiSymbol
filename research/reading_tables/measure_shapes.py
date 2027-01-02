"""Compile source and training labels into fixed tensors. No model state is required."""

import sys
import numpy as np
from . import study as s
from .study import c
from .lessons import PLAN


from .measures import build


def main(pin):
    t, b, pre = s.begin(
        "measures",
        [
            s.R / "measure_shapes.py",
            s.R / "measures.py",
            s.path("lessons"),
            s.E / "pattern.py",
            s.R / "lessons.py",
            c.check(s.A / "learning.md", PLAN),
        ],
        "identities",
        pin,
    )
    lessons = s.read("lessons", pre["lessons"])
    items = s.lines("comparison.jsonl.gz", pre)
    arrays, counts = build(items)
    assert len(items) == lessons["rows"] and counts == lessons["counts"]
    assert (
        int((arrays["column"] == -100).sum())
        == int((arrays["key"] == 0).sum())
        == lessons["negatives"]
    )
    assert all(np.all(np.isfinite(x)) for x in arrays.values())
    item = s.W / "measures.npz"
    sha = c.install(item, lambda f: np.savez_compressed(f, **arrays))
    with np.load(item, allow_pickle=False) as q:
        for k, v in arrays.items():
            assert np.array_equal(v, q[k])
    s.finish(
        "measures",
        t,
        b,
        {item.name: sha},
        identities=pin,
        lessons=pre["lessons"],
        examples=len(items),
        counts=counts,
        shape={k: list(v.shape) for k, v in arrays.items()},
        candidate_cells=int(arrays["exists"].sum()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
