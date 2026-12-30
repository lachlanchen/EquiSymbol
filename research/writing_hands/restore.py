"""Reopen every final checkpoint and read the untouched reserved line segments."""

from time import perf_counter
import sys

import numpy as np
import torch

from research.paired_type import audit as parent, study as old
from . import learn as a, study as s
from .study import c

LOG = "lines.jsonl.gz"


def claims(pin):
    claims = {}
    for arm in reversed(s.ARMS):
        doc = s.read(arm, pin)
        claims[arm] = pin
        pin = doc["earlier"]
    assert pin is None
    return claims


def load(name, claims, device):
    if name == "original":
        return parent.load(old.read("pair", s.STOCK), device)
    doc = s.read(name, claims[name])
    assert (
        doc["steps"] == a.TOTAL
        and doc["preflight"] == s.read("print", claims["print"])["preflight"]
    )
    k = name + ".safetensors"
    sensor = parent.camera.Camera.load(
        s.file(doc, k), doc["files"][k], "pair", old.W / a.f.m.GRID, doc["grid"], device
    )
    assert (
        a.f.old.code(sensor.network) == doc["state"]
        and a.f.parameters(sensor.network) == doc["parameters"]
    )
    return sensor


def inspect(name, claims):
    doc = s.read(name, claims[name])
    trace = np.load(s.file(doc, name + ".npy"), allow_pickle=False)
    assert trace.shape == (a.TOTAL, 6) and np.isfinite(trace).all()
    np.testing.assert_array_equal(trace[:, 0], np.arange(1, len(trace) + 1))
    np.testing.assert_array_equal(
        trace[:, 1], [a.rate(i) for i in range(1, len(trace) + 1)]
    )
    assert np.all(trace[:, 2] > 0) and np.all(np.diff(trace[:, -1]) > 0)
    assert np.all(trace[:, 3] > 0 if name == "predict" else trace[:, 3] == 0)
    assert doc["initial"] == old.read("pair", s.STOCK)["state"]
    assert doc["training_only"] > 0 if name == "predict" else doc["training_only"] == 0
    assert doc["course"] == a.order()[1]
    by = trace[:, 2:4].reshape(s.EPOCHS, a.PERIOD, 2).mean(axis=1)
    return dict(
        objectives=by.tolist(),
        seconds=doc["duration"],
        parameters=doc["parameters"],
        extra=doc["training_only"],
        board=doc["board"],
        nbytes=doc["bytes"],
    )


@torch.inference_mode()
def main(pin):
    release = claims(pin)
    t, b = s.begin(
        "restore",
        *(c.check(s.path(arm), v) for arm, v in release.items()),
        c.check(old.path("restore"), s.RESTORE),
        s.R / "restore.py",
        old.R / "audit.py",
        "equisymbol/paired_capture.py",
        *a.f.files(s.MATERIAL),
        gpu=True,
    )
    torch.set_float32_matmul_precision("highest")
    meter = s.energy.energy()
    data = old.read("material", s.MATERIAL)
    logs = [r for r in old.rows(data, a.f.m.LOG) if r["extra"]]
    x, y = a.f.arrays(data)
    x, y = x[2 * a.f.m.N :], y[2 * a.f.m.N :]
    assert len(logs) == len(x) == len(y) == 768
    out = {}
    all_lines = []
    for name in s.ALL:
        stats = {} if name == "original" else inspect(name, release)
        sensor = load(name, release, "cuda")
        paths = []
        start = perf_counter()
        for j in range(0, len(x), a.B):
            v, ids = sensor.network(x[j : j + a.B])
            assert torch.isfinite(v).all()
            paths.extend(ids.cpu().tolist())
        stats["read_seconds"] = perf_counter() - start
        diag = [
            dict(
                arm=name,
                index=q["index"],
                unfamiliar=q["typeset"] == 4,
                balanced=q["shuffled"],
                backed=q["fallback"],
                label=v[1 : 1 + v[0]].tolist(),
                path=p,
            )
            for q, v, p in zip(logs, y, paths, strict=True)
        ]
        all_lines.extend(diag)
        score = {}
        for k, shuffled in (("passage", False), ("shuffled", True)):
            both = [entry for entry in diag if entry["balanced"] == shuffled]
            assert len(both) == 384
            score[k] = {"both": parent.totals(both)}
            for group, unknown in (("held_font", True), ("earlier_fonts", False)):
                part = [
                    d
                    for d in diag
                    if d["unfamiliar"] == unknown and d["balanced"] == shuffled
                ]
                assert len(part) == 192
                score[k][group] = parent.totals(part) | dict(
                    fallback=sum(r["backed"] for r in part)
                )
        if name == "original":
            prior = old.read("restore", s.RESTORE)["releases"]["pair"]["score"]
            assert prior == score
        stats["score"] = score
        print(name, score["passage"], flush=True)
        out[name] = stats
    files = {LOG: c.rows(s.W / LOG, all_lines)}
    s.finish("restore", t, b, board=meter, training=release, files=files, results=out)


if __name__ == "__main__":
    main(sys.argv[1])
