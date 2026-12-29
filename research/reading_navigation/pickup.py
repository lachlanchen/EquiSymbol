"""Full candidate search after both terminal model states are fixed."""

import sys
from time import perf_counter
from collections import Counter
import numpy as np
import torch

from equisymbol.reading_on import routes
from . import course as k, study as s, collection as d, passages as h
from .study import c, o


def load(receipt):
    room = k.base()
    model, count = k.model(room)
    assert count == receipt["parameters"]
    name = receipt["stage"] + ".safetensors"
    weights = k.cv.answer.load(s.W / name, receipt["files"][name])
    model.install(weights)
    return room, model.eval().requires_grad_(False)


def save_panel(model, data, phase, picks, files):
    room, net = model
    n = sum(len(row["windows"]) for row in data.rows)
    # Each endpoint vector has its own length. Mask padded entries by omission.
    features = np.zeros((n, 449), np.float32)
    pos = 0
    elapsed = []
    for i, row in enumerate(data.rows):
        sample = data.document(row)
        qq = data.ink(data.query(row, phase))
        torch.cuda.synchronize()
        begin = perf_counter()
        best, full = routes.read(room, net, sample, qq)
        torch.cuda.synchronize()
        elapsed.append(perf_counter() - begin)
        cols = full.left.shape[1]
        block = features[pos : pos + len(sample)]
        block[:, 0] = full.value
        block[:, 1 : 1 + cols] = full.left
        block[:, 225 : 225 + cols] = full.right
        pos += len(sample)
        picks[i][phase] = best
        if (i + 1) % 250 == 0:
            print(phase, i + 1, pos, round(sum(elapsed), 2), flush=True)
    assert n == pos and np.isfinite(features).all()
    h.manifest(files, phase + ".npy", features)
    h.manifest(files, phase + "-width.npy", net.length.detach().cpu().numpy())
    return dict(
        seconds=sum(elapsed),
        windows=n,
        median_ms=float(np.median(elapsed) * 1e3),
        p95_ms=float(np.percentile(elapsed, 95) * 1e3),
    )


def main(control, predict):
    t, b = s.begin(
        "pickup",
        s.path("control"),
        s.path("predict"),
        s.path("reserve"),
        *k.SOURCES,
        s.R / "collection.py",
        s.R / "pickup.py",
        o.S / "routes.py",
        gpu=True,
    )
    entries = {"control": control, "predict": predict}
    fits = {k: s.read(k, v) for k, v in entries.items()}
    first = fits["control"]
    for key in (
        "order",
        "exposures",
        "preflight",
        "parameters",
        "initial",
        "basis",
        "steps",
    ):
        assert first[key] == fits["predict"][key]
    pre = s.read("preflight", first["preflight"])
    catalog = s.read("lessons", pre["lessons"])
    data = d.Collection(s.read("reserve", catalog["reserve"]))
    torch.set_float32_matmul_precision("highest")
    start = o.s.energy()
    outputs = [dict(id=q["id"]) for q in data.rows]
    files = {}
    costs = {}
    for phase in s.NAMES:
        net = load(fits[phase])
        costs[phase] = save_panel(net, data, phase, outputs, files)
        if phase == "predict":
            costs["other"] = save_panel(net, data, "other", outputs, files)
        del net
    assert files["predict-width.npy"] == files["other-width.npy"]
    for row in outputs:
        assert set(row) == {"id", *d.CASES}
    files["picked.gz"] = c.rows(s.W / "picked.gz", outputs)
    board = k.limit(o.s.measure(start))
    s.publish(
        "pickup",
        t,
        b,
        reserve=catalog["reserve"],
        fits=entries,
        rows=len(outputs),
        files=files,
        board=board,
        search=costs,
        different=Counter(
            a for a in d.CASES for r in outputs if r[a]["window"] != r[a]["evidence"]
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
