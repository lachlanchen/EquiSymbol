"""Bind three complete inference paths. Each path contains a single language body."""

from __future__ import annotations
import gc
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from equisymbol import field_system as model, one_field as f
from research.document_reading import release as scans
from research.stream_legend import sha, read, write
from research.train_stream_glance import signature
from . import common as c, learn, layout

OUT = c.PUBLIC / "release.json"
SOURCES = sorted(
    set(
        learn.CODE
        + scans.FILES
        + learn.emit.CODE
        + (
            "research/one_field/release.py",
            "equisymbol/field_system.py",
            "equisymbol/one_field.py",
            "equisymbol/page_flow.py",
            "equisymbol/alphabet_attention.py",
            "equisymbol/uncertain_page.py",
            "equisymbol/reading_session.py",
            "equisymbol/evidence.py",
            "equisymbol/open_page.py",
            "equisymbol/visual_language.py",
            "equisymbol/visual_cache.py",
            "equisymbol/vision.py",
            "equisymbol/visual_moments.py",
            "equisymbol/visual_runs.py",
            "equisymbol/flow_planes.cpp",
            "equisymbol/flow_runs.cpp",
            "equisymbol/visual_runs.cpp",
        )
    )
)


def header(arm):
    return learn.paths(arm)[1] / "model.json"


def binding(trial, scan_bundle, direct, next_target, aligned):
    x = learn.verify_trial(trial)
    scans.check(scan_bundle)
    fit = {}
    for arm, digest in zip(c.ORDER, (direct, next_target, aligned), strict=True):
        summary, folder = learn.paths(arm)
        rec = read(summary)
        if (
            not digest
            or digest != sha(summary)
            or rec["weights"] != sha(folder / "delta.safetensors")
            or rec["job"]["trial"] != trial
            or rec["job"]["arm"] != arm
        ):
            raise ValueError("Unverified document adaptation")
        assert rec["job"]["parent"] == rec["original"] == x["arms"][arm]["meta"]["parent"]
        assert rec["step"] == rec["updates"] == x["schedule"]["steps"]
        fit[arm] = digest
    assert sha(CAMERA) == CAMERA_SHA
    return dict(
        **c.bind(c.RULE, *SOURCES),
        inputs=[trial, scan_bundle, direct, next_target, aligned],
        layout=x["bindings"]["choice"],
        study=x["bindings"]["prior"],
        corrections=fit,
        scan=scan_bundle,
        trial=trial,
        eye=CAMERA_SHA,
    )


def fields(arm):
    out = header(arm)
    manifest = read(learn.emit.OUT)
    x = manifest["bindings"]
    orig = read(scans.OUT)
    sources = orig["binding"]["files"]
    root = learn.paths(arm)[1]

    def provide(file, digest):
        where = Path(file)
        if not digest or sha(where) != digest:
            raise ValueError("Corrupt inference asset")
        return dict(path=os.path.relpath(where, root), sha256=digest, bytes=where.stat().st_size)

    files = dict(
        body=provide(learn.transfer.paths(arm)[1] / "weights.safetensors", x["fits"][arm]["reader"]),
        pen=provide(learn.emit.base.model_files()[1], x["writer"]),
        lines=provide(learn.emit.base.fit.paths("joint")[1], x["camera"]),
        detect=provide(scans.o.paths("locate")[1], sources["locate"]["weights"]),
        words=provide(scans.o.paths("read")[1], sources["read"]["weights"]),
        directions=provide(scans.K, orig["directions"]),
        corrections=provide(root / "delta.safetensors", read(learn.paths(arm)[0])["weights"]),
        layout=provide(layout.FILE, read(layout.OUT)["weights"]),
    )
    if x["reuse"]:
        files["table"] = provide(learn.emit.cache.PATH, x["table"])
    parts = orig["models"]["spatial"]["inventory"]["components"]
    count = (
        manifest["models"][arm]["inventory"]["total"]
        + parts["camera"]
        + parts["detector"]
        + f.CORRECTIONS
        + f.ROUTER
    )
    return out, dict(
        format=model.FORMAT,
        arm=arm,
        files=files,
        parameters=count,
        certificate=x["common"],
        eye=CAMERA_SHA,
        printed=orig["binding"]["alphabet"],
    )


def inspect(arm, net):
    # Check *all* keys of all trained modules, including unused writer and layout heads.
    rec = read(learn.paths(arm)[0])
    doc = read(scans.OUT)
    parent = read(learn.emit.OUT)["models"][arm]["inventory"]
    report = net.inventory()
    assert report["lines"] == parent
    assert net.scans.net.base is net.language.context.layer
    assert net.scans.context.eye is net.language.context.eye
    assert signature(net.language.context.layer) == rec["original"]
    assert signature(net.scans.net) == rec["final"]
    assert scans.o.digest(net.scans.directions) == doc["models"]["spatial"]["directions"]
    for k, m in (("locate", net.scans.detector), ("read", net.scans.camera)):
        assert signature(m) == doc["binding"]["files"][k]["final"]
    return report


def compile_arm(arm, b):
    file, h = fields(arm)
    write(file, h)
    pin = sha(file)
    t = perf_counter()
    net = model.OneField.load(file, pin, device="cpu")
    time = perf_counter() - t
    inv = inspect(arm, net)
    assert signature(net.layout) == signature(layout.restore(b["layout"], "cpu"))
    # The frozen page and adapted page must also agree after independent reconstruction.
    parent = net.language.context.layer
    restored = learn.restore_corrections(parent, arm, b["corrections"][arm], b["trial"])
    assert signature(restored) == signature(net.scans.net)
    sizes = {k: x["bytes"] for k, x in h["files"].items()}
    sizes.update(eye=CAMERA.stat().st_size, manifest=file.stat().st_size)
    return dict(
        sha256=pin,
        weight_files={k: v["sha256"] for k, v in h["files"].items()},
        footprint=sizes,
        total_bytes=sum(sizes.values()),
        inventory=inv,
        under_one_percent=inv["parameters"] * 100 < f.LARGE,
        compilation_load_seconds=time,
    )


def verified(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unverified deployment")
    x = read(OUT)
    assert x["bindings"] == binding(*x["bindings"]["inputs"])
    assert set(x["models"]) == set(c.ORDER)
    for arm, info in x["models"].items():
        file, h = fields(arm)
        assert sha(file) == info["sha256"] and h == read(file)
    return x


def restore(report, arm, device, *, capture=False):
    x = report["models"][arm]
    net = model.OneField.load(header(arm), x["sha256"], device=device, capture=capture)
    assert net.inventory()["parameters"] == x["inventory"]["parameters"]
    return net


def main(*pins):
    cg, t = c.setup([OUT] + [header(a) for a in c.ORDER], cpu=True)
    torch.set_num_threads(1)
    b = binding(*pins)
    models = {}
    for a in c.ORDER:
        models[a] = compile_arm(a, b)
        print(a, models[a]["inventory"]["parameters"], models[a]["total_bytes"], flush=True)
        gc.collect()
    assert len({m["inventory"]["parameters"] for m in models.values()}) == 1
    write(OUT, dict(bindings=b, models=models, cost=c.cpu_cost(cg, t), reference=f.LARGE))
    assert verified(sha(OUT))["bindings"] == b
    print("terminal release", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
