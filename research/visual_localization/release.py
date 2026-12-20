"""Bind the existing backbone, new visual heads, detector and optional spelling basis."""

from __future__ import annotations
import os
import sys
from time import perf_counter

import torch
from safetensors.torch import load_file

from equisymbol import located_load as engine
from research.document_reading import release as scans, optics
from . import train as tr, collect as c, population as p

FILES = (
    "equisymbol/located.py",
    "equisymbol/located_load.py",
    "equisymbol/visual_trace.py",
    "equisymbol/ink_pointer.py",
    "equisymbol/scan_pixels.py",
    "equisymbol/scan_vision.py",
    "equisymbol/scan_plane.py",
    "equisymbol/visual_features.py",
    "radial/stream_folio.py",
    "radial/stream_field.py",
    "radial/ilm/paper.py",
)
OUT = engine.DEFAULT


def entry(file, expected, count):
    if not expected or p.sha(file) != expected:
        raise ValueError("Wrong learned state")
    return dict(
        path=str(file), sha256=expected, bytes=file.stat().st_size, parameters=count
    )


def models(projection, trial, geometry, visual, predictive, optical):
    b = tr.bind(projection)
    data = c.load_projection(projection)
    reset = tr.verification(trial, b)
    prefix = p.read(c.TRIAL)
    prior = prefix["binding"]
    t = prefix["weights"]["learned"]
    assert prior == data["binding"] and prior["weights"] == prefix["weights"]["sha256"]
    if not optical or p.sha(scans.OUT) != optical:
        raise ValueError("Optical compiler receipt required")
    r = p.read(scans.OUT)
    if not r.get("complete") or r["binding"]["pins"][1:3] != [
        p.PINS["locate"],
        p.PINS["read"],
    ]:
        raise ValueError("Wrong optical models")
    table = {}
    shapes = {}
    base_files = p.read(c.prep.OUT)["bindings"]["files"]
    for key in ("locate", "read"):
        meta, weight = optics.paths(key)
        if p.sha(meta) != p.PINS[key]:
            raise ValueError("Wrong optics")
        ref = p.read(meta)
        if ref["binding"]["projection"] != p.PINS["projection"]:
            raise ValueError("Changed page split")
        table[key] = entry(weight, ref["weights"], ref["parameters"])
    columns = load_file(scans.K)["ink"]
    if optics.digest(columns) != ref["camera"]["active"]:
        raise ValueError("Wrong directions")
    table["directions"] = entry(scans.K, r["directions"], 0)
    for arm, pin in zip(tr.LEARN, (geometry, visual, predictive), strict=True):
        meta, state = tr.paths(arm)
        if not pin or p.sha(meta) != pin:
            raise ValueError("Unknown visual run")
        trained = p.read(meta)
        result = trained["result"]
        if (
            trained["trial"] != trial
            or trained["binding"] != b
            or trained["plan"] != reset["plan"]
            or result["completed"] != reset["plan"]["updates"]
            or result["arm"] != arm
            or result["initial"] != reset["result"][arm]["initial"]
            or result["checkpoint"]["parameters"] != reset["result"][arm]["parameters"]
            or any(
                x["questions"] != data["summary"]["queries"] for x in result["epochs"]
            )
            or len(result["epochs"]) != b["passes"]
        ):
            raise ValueError("Training mismatch " + arm)
        c.ensure(trained["cost"])
        fit = result["checkpoint"]
        table[arm] = entry(state, fit["sha256"], fit["parameters"])
        if tr.digest(load_file(state)) != fit["state"]:
            raise ValueError("Tensor digest")
        m = dict(
            backbone=t,
            pointer=fit["parameters"],
            detector=table["locate"]["parameters"],
            optional_camera=table["read"]["parameters"],
        )
        shapes[arm] = m | dict(total=sum(m.values()), fixed_directions=columns.numel())
    return dict(
        format="visual-selector/1",
        method=c.METHOD,
        pins=[projection, trial, geometry, visual, predictive, optical],
        code={f: p.sha(f) for f in FILES},
        compiler=p.sha(__file__),
        backbone=base_files,
        implementation=prior["implementation"],
        parameters=shapes,
        torch=torch.__version__,
        assets=table,
    )


def check(pin):
    if not pin or p.sha(OUT) != pin:
        raise ValueError("Unverified release")
    row = p.read(OUT)
    if {k: v for k, v in row.items() if k != "cost"} != models(*row["pins"]):
        raise ValueError("Components changed")
    return row


def main(*pins):
    os.umask(0o077)
    t0 = perf_counter()
    root = p.bounds(6, False)
    if OUT.exists():
        raise FileExistsError(OUT)
    payload = models(*pins)
    if not all(
        p.sha(engine.SOURCE / f) == sig for f, sig in payload["backbone"].items()
    ):
        raise ValueError("Missing frozen base")
    payload["cost"] = p.receipt(root, t0)
    assert payload["cost"]["seconds"] < 1500 and not payload["cost"]["swap_bytes"]
    p.write(OUT, payload)
    sig = p.sha(OUT)
    assert check(sig) == payload
    print("terminal", sig, payload["parameters"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
