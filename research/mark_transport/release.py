"""Export each adaptation as a normal four-block reader with shared optics."""

from __future__ import annotations
import gc
import os
import sys
from time import perf_counter

from equisymbol.geometry_system import System
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.evidence_geometry import release as previous
from research.question_change import paths as d
from research.stream_legend import read, sha
from research.train_stream_glance import signature
from . import train, course as c

OUT = c.PUBLIC / "release.json"
ARMS = ("initial", *train.ARMS)


def header(arm, student):
    if arm == "initial":
        return previous.header(student)
    return train.paths(arm)[0] / "model.json"


def bindings(trial, *fits):
    dry = d.read(train.TRIAL, trial)
    b = dry["bindings"]
    assert dry["admitted"] and train.bind(b["selection"]) == b
    origin = b["student"]
    book = previous.verify(b["release"])
    parent = book["models"][origin]
    fitted = {"initial": b["parents"][origin]}
    for arm, pin in zip(train.ARMS, fits, strict=True):
        root, path = train.paths(arm)
        r = d.read(path, pin)
        assert (arm, trial, origin) == (r["arm"], r["trial"], r["student"])
        assert (
            r["roster"] == dry["roster"]
            and r["steps"] == r["roster"]["steps"] == r["checkpoints"][-1]["step"]
        )
        assert r["assignment"] == fitted["initial"]["assignment"]
        assert (
            r["checkpoints"][-1]["plain"]["requests"]
            == d.PAIRS * 2
            == r["checkpoints"][-1]["second"]["requests"]
        )
        d.check(root / "reader.safetensors", r["weights"])
        fitted[arm] = {k: r[k] for k in ("weights", "signature", "assignment")}
    assert len(set(v["signature"] for v in fitted.values())) == len(ARMS)
    return dict(
        training=[trial, *fits],
        initial=origin,
        reference=parent,
        models=fitted,
        decision=b["selection"],
        code=sha(__file__),
    )


def spec(arm, b):
    first = b["initial"]
    origin = header("initial", first)
    parent = d.read(origin, b["reference"]["manifest"])
    if arm == "initial":
        return parent
    out = header(arm, first).parent
    files = {}
    for name, data in parent["files"].items():
        src = origin.parent / data["path"]
        pin = data["sha256"]
        if name == "reader":
            src = out / "reader.safetensors"
            pin = b["models"][arm]["weights"]
        d.check(src, pin)
        files[name] = dict(path=os.path.relpath(src, out), sha256=pin, bytes=src.stat().st_size)
    return dict(parent, files=files, arm=arm)


def verify(pin):
    rel = d.read(OUT, pin)
    b = rel["bindings"]
    assert b == bindings(*b["training"]) and tuple(rel["models"]) == ARMS
    for arm, data in rel["models"].items():
        assert d.read(header(arm, b["initial"]), data["manifest"]) == spec(arm, b)
        assert data["inventory"] == b["reference"]["inventory"]
    return rel


def load(arm, rel, device="cpu"):
    b = rel["bindings"]
    return System.load(
        header(arm, b["initial"]), rel["models"][arm]["manifest"], device=device, capture=False
    )


def main(*pins):
    tick = perf_counter()
    root = bounds(8, False)
    if OUT.exists():
        raise FileExistsError("Keep the original four releases")
    b = bindings(*pins)
    docs = {}
    for arm in ARMS:
        manifest = header(arm, b["initial"])
        if arm != "initial":
            d.save(manifest, spec(arm, b))
        digest = sha(manifest)
        net = System.load(manifest, digest, device="cpu", capture=False)
        assert signature(net.reader) == b["models"][arm]["signature"] and len(net.reader.layers) == 4
        inv = net.inventory()
        assert inv == b["reference"]["inventory"]
        docs[arm] = dict(
            manifest=digest,
            inventory=inv,
            bytes=sum(p["bytes"] for p in read(manifest)["files"].values())
            + previous.CAMERA.stat().st_size
            + manifest.stat().st_size,
        )
        del net
        gc.collect()
    d.save(OUT, dict(bindings=b, models=docs, cost=receipt(root, tick)))
    print(sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
