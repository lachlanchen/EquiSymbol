"""Validate all actual steps and reload the sole terminal network in each arm."""

from pathlib import Path
import sys
import torch
import numpy as np
from safetensors.torch import load as weights
from equisymbol import paired_capture, visual_grid as grid, third_coordinate
from research.writing_hands import study as parent
from research.paired_type import study as old
from . import learn as a, study as s
from .study import c


def bindings(pin):
    return [
        c.check(s.path("cross"), pin),
        s.R / "restore.py",
        s.R / "learn.py",
        s.R / "train.py",
        "equisymbol/third_coordinate.py",
        "equisymbol/paired_capture.py",
        "equisymbol/paired_type.py",
        "equisymbol/visual_grid.py",
        c.check(parent.path("hands"), s.HANDS),
    ]


def claims(pin):
    result = {"hands": s.HANDS}
    pre = None
    for name in reversed(s.ARMS):
        doc = s.read(name, pin)
        assert doc["steps"] == a.TOTAL and (pre is None or pre == doc["preflight"])
        pre = doc["preflight"]
        result[name] = pin
        pin = doc["earlier"]
    assert pin is None
    return result, pre


def load(name, claims, device):
    owner = parent if name == "hands" else s
    doc = owner.read(name, claims[name])
    path = owner.file(doc, name + ".safetensors")
    network = third_coordinate.Eye(name)
    network.load_state_dict(weights(Path(path).read_bytes()), strict=True)
    assert all(torch.isfinite(t).all() for t in network.state_dict().values())
    assert (
        a.f.old.code(network) == doc["state"]
        and a.f.parameters(network) == doc["parameters"]
    )
    alphabet = grid.Grid.load(old.W / a.f.m.GRID, doc["grid"])
    network.requires_grad_(False).eval().to(
        device=device, memory_format=torch.channels_last
    )
    return paired_capture.Camera(network, device, doc["files"][path.name], alphabet)


def main(pin):
    t, b = s.begin("restore", *bindings(pin))
    weights, pre = claims(pin)
    test = s.read("preflight", pre)
    reports = {}
    for name in s.ALL:
        sensor = load(name, weights, "cpu")
        reports[name] = {
            "parameters": a.f.parameters(sensor.network),
            "release": sensor.release,
        }
        if name == "hands":
            continue
        doc = s.read(name, weights[name])
        first = test["runs"][name]
        assert all(
            doc[k] == first[k] for k in ("exposure", "initial", "parameters", "course")
        )
        assert doc["restore"] < 1e-4 and doc["training_only"] == 0
        trace = np.load(s.file(doc, name + ".npy"), allow_pickle=False)
        assert trace.shape == (a.TOTAL, 6) and np.isfinite(trace).all()
        np.testing.assert_array_equal(trace[:, 0], np.arange(1, a.TOTAL + 1))
        np.testing.assert_array_equal(
            trace[:, 1], [a.rate(i + 1) for i in range(a.TOTAL)]
        )
        assert (
            np.all(trace[:, 2] > 0)
            and np.all(trace[:, 3] == 0)
            and np.all(np.diff(trace[:, 5]) > 0)
        )
        reports[name].update(
            exposure=doc["exposure"],
            seconds=doc["duration"],
            bytes=doc["bytes"],
            board=doc["board"],
            losses=trace[:, 2].reshape(a.EPOCHS, a.PERIOD).mean(1).tolist(),
        )
    assert len({r["release"] for r in reports.values()}) == len(s.ALL)
    s.finish(
        "restore",
        t,
        b,
        training=weights,
        preflight=pre,
        source=test["source"],
        audit=reports,
    )


if __name__ == "__main__":
    main(sys.argv[1])
