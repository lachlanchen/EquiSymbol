"""Measure edit cost on authentic and order-shuffled archived diagnostic strips."""

from time import perf_counter
from collections import Counter
import sys
import torch
from rapidfuzz.distance import Levenshtein
import numpy as np
from research.writing_hands import restore as earlier
from . import study as s, fit, emit
from .study import c

LOG = "line-audit.jsonl.gz"


def main(pin):
    result = s.read("result", pin)
    release = s.read("read", s.read("seal", result["seal"])["read"])
    prior = s.read("fit", release["training"])
    t, b = s.begin(
        "lines",
        s.R / "lines.py",
        s.R / "fit.py",
        s.R / "emit.py",
        c.check(s.path("result"), pin),
        *fit.CLOSURE,
        fit.old.path("material"),
    )
    torch.set_num_threads(1)
    _, _, record = s.anchor()
    diagnostic = s.hx.read("restore", record["training"])
    historical = [x for x in s.hx.rows(diagnostic, earlier.LOG) if x["arm"] == "hands"]
    m, old = fit.m, fit.old
    data = old.read("material", s.hx.MATERIAL)
    n = 2 * m.EXTRA
    assert len(historical) == n == 768
    x = np.fromfile(
        old.file(data, m.IMAGES), "u1", offset=m.N * 32 * 768, count=n * 32 * 768
    ).reshape(n, 32, 768)
    y = np.fromfile(
        old.file(data, m.CODES), "<u2", offset=m.N * 24 * 2, count=n * 24
    ).reshape(n, 24)
    cam, _ = emit.restore(prior)
    counts = Counter()
    rows = []
    tic = perf_counter()
    for j in range(0, n, 64):
        batch = torch.from_numpy(x[j : j + 64])
        with torch.inference_mode():
            _, check = cam.camera.network(batch)
        paths, cond = fit.camera.frames(cam.camera.network, batch)
        assert np.array_equal(check.numpy(), paths)
        for k, path in enumerate(paths):
            cam.trace = []
            i = j + k
            ref = historical[i]
            label = y[i].astype(int).tolist()
            assert (i + m.N, label) == (ref["index"], ref["label"])
            states = cam.analyze(path, [v[k] for v in cond], s.ARMS, counts)
            views = {z: a.tolist() for z, a in states.items()}
            rows.append(
                dict(
                    index=ref["index"],
                    target=label,
                    group=("shuffled" if ref["balanced"] else "passage"),
                    face="new" if ref["unfamiliar"] else "earlier",
                    readings=views,
                    trace=c.digest(cam.trace[0].tobytes()),
                    edits={
                        z: Levenshtein.distance(seq, label) for z, seq in views.items()
                    },
                )
            )
    wall = perf_counter() - tic
    table = {}
    for kind in ("passage", "shuffled"):
        table[kind] = {}
        for face in ("new", "earlier", "all"):
            cohort = [
                r
                for r in rows
                if r["group"] == kind and (face == "all" or r["face"] == face)
            ]
            assert len(cohort) == (384 if face == "all" else 192)
            table[kind][face] = {}
            for m in s.ARMS:
                diffs = [r["edits"][m] for r in cohort]
                local = [r["edits"]["local"] for r in cohort]
                table[kind][face][m] = dict(
                    n=len(cohort),
                    edits=sum(diffs),
                    rate=sum(diffs) / (len(diffs) * 24),
                    exact=diffs.count(0),
                    better=int(np.sum(np.less(diffs, local))),
                    worse=int(np.sum(np.greater(diffs, local))),
                )
    files = {LOG: c.rows(s.W / LOG, rows)}
    s.finish(
        "lines",
        t,
        b,
        result=pin,
        files=files,
        counts=counts,
        seconds=wall,
        summary=table,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
