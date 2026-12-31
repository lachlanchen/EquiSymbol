"""Full grid evaluation of all changed and unchanged marks on prior CPU lines."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein
import torch
from research.reading_chain import lines as trial
from equisymbol import side_camera as lens
from . import emit as p, study as s
from .study import c

LOG = "lines.jsonl.gz"
PREVIOUS = "e0891d18de713923a7aec5f1c2158a3342cf6e244c63c50a787c108728430880"


def exhaustive(source, axes, z, hole):
    ref = np.asarray(source)
    u, v = np.divmod(ref, 64)
    n = len(u)
    a, b = axes
    x = np.rint(np.maximum(0, a[np.arange(n), u, None] - a) * 4096)
    y = np.rint(np.maximum(0, b[np.arange(n), v, None] - b) * 4096)
    optical = (x[:, :, None] + y[:, None, :]).reshape(n, -1)
    context = np.rint(4096 * np.minimum(6.0, z.max(axis=1, keepdims=True) - z))
    costs = optical + context
    costs[:, hole] = np.inf
    return np.where(
        costs[np.arange(n), ref] == costs.min(axis=1), ref, costs.argmin(axis=1)
    )


def main(pin):
    report = s.read("result", pin)
    assert report["verified"]
    prior = trial.s.read("lines", PREVIOUS)
    read = s.read("read", s.read("seal", report["seal"])["read"])
    m, old = trial.fit.m, trial.fit.old
    t, b = s.begin(
        "lines",
        c.check(s.path("result"), pin),
        *trial.fit.CLOSURE,
        "research/reading_chain/lines.py",
        c.check(trial.s.path("lines"), PREVIOUS),
        old.path("material"),
    )
    torch.set_num_threads(1)
    data = old.read("material", trial.s.hx.MATERIAL)
    n = 2 * m.EXTRA
    assert n == 768
    records = list(trial.s.rows(prior, trial.LOG))
    assert len(records) == n
    pictures = np.fromfile(
        old.file(data, m.IMAGES), "u1", offset=m.N * 32 * 768, count=n * 32 * 768
    ).reshape(n, 32, 768)
    target = np.fromfile(
        old.file(data, m.CODES), "<u2", offset=m.N * 24 * 2, count=n * 24
    ).reshape(n, 24)
    cam = p.restore(read["course"], read["dense"], read["product"])
    checked = Counter()
    results = []

    def test(mode, words, fields, logits, gap, choices):
        direct = exhaustive(words, fields, logits, gap)
        assert np.array_equal(choices, direct)
        checked[mode] += len(choices)

    tic = perf_counter()
    for j in range(0, n, 64):
        paths, fields = lens.chain.frames(
            cam.camera.network, torch.from_numpy(pictures[j : j + 64])
        )
        for k, path in enumerate(paths):
            rec = records[j + k]
            labels = target[j + k].tolist()
            assert (rec["index"], rec["target"]) == (m.N + j + k, labels)
            raw, axes = lens.chain.segments(path, [a[k] for a in fields])
            assert raw.tolist() == rec["readings"]["local"]
            modes = lens.repair(raw, axes, cam.hole, cam.decoders, audit=test)
            out = {a: v.tolist() for a, v in modes.items()}
            out["forward"] = lens.old.read_line(raw, *axes, 96, cam.hole, cam.links)[
                "forward"
            ].tolist()
            assert out["forward"] == rec["readings"]["forward"]
            results.append(
                dict(
                    index=j + k,
                    group=rec["group"],
                    view=rec["face"],
                    target=labels,
                    choices=out,
                    edits={
                        name: Levenshtein.distance(a, labels) for name, a in out.items()
                    },
                )
            )
    seconds = perf_counter() - tic
    assert len(checked) == 3 and len(set(checked.values())) == 1
    summary = {}
    for name in ("passage", "shuffled"):
        summary[name] = {}
        for view in ("new", "earlier", "all"):
            selected = [
                row
                for row in results
                if row["group"] == name and (view == "all" or row["view"] == view)
            ]
            assert len(selected) == (384 if view == "all" else 192)
            summary[name][view] = {}
            for mode in p.MODES:
                edits = [row["edits"][mode] for row in selected]
                comp = [row["edits"]["forward"] for row in selected]
                summary[name][view][mode] = dict(
                    n=len(edits),
                    edits=sum(edits),
                    exact=edits.count(0),
                    better=int(np.sum(np.less(edits, comp))),
                    worse=int(np.sum(np.greater(edits, comp))),
                )
    files = {LOG: c.rows(s.W / LOG, results)}
    s.finish(
        "lines",
        t,
        b,
        verified=True,
        result=pin,
        files=files,
        summary=summary,
        exhaustive=checked,
        seconds=seconds,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
