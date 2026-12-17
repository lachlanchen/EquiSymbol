"""Assemble a single visual language model with its long-page corrections."""

from __future__ import annotations
import gc
import os
import sys
from pathlib import Path
from time import perf_counter
import torch

from equisymbol import whole_page as m, one_field as adapter
from radial.stream_unlabelled_reader import CAMERA, CAMERA_SHA
from research.stream_legend import sha, read, write
from research.train_stream_glance import signature
from research.question_change import paths as d
from research.one_field import common as c, release as document
from research.evidence_geometry import release as short
from . import learn, prepare as a

ARMS = learn.ARMS
OUT = a.PUBLIC / "release.json"
CODE = sorted(
    set(
        (
            *learn.FILES,
            *document.SOURCES,
            *short.CODE,
            *a.CODE,
            "research/page_memory/release.py",
            "equisymbol/whole_page.py",
            "equisymbol/scan.py",
            "equisymbol/phrases.py",
            "equisymbol/visual_workspace.py",
            "equisymbol/lightbox.py",
            "equisymbol/field.py",
        )
    )
)


def header(arm):
    return learn.paths(arm)[1] / "model.json"


def binding(trial, field, page, local):
    x = learn.admit(trial)
    z = x["bindings"]
    common = document.verified(field)
    parent = short.verify(z["language"])
    assert common["bindings"]["layout"] == z["layout"]
    pair = {}
    for name, pin in zip(ARMS, (page, local), strict=True):
        out, folder = learn.paths(name)
        row = d.read(out, pin)
        d.check(folder / "delta.safetensors", row["weights"])
        assert row["job"]["trial"] == trial and row["job"]["arm"] == name
        assert row["step"] == row["updates"] == x["schedule"]["steps"]
        assert row["view_exposures"] == 73412 * x["schedule"]["epochs"]
        assert row["original"] == row["job"]["parent"] == x["arms"][name]["meta"]["parent"]
        assert row["job"]["initial"] == x["arms"][name]["meta"]["initial"]
        pair[name] = pin
    assert parent["models"][z["name"]]["manifest"] == z["manifest"]
    return dict(
        inputs=[trial, field, page, local],
        source=z["language"],
        arm=z["name"],
        body=z["manifest"],
        camera=common["models"]["aligned"]["sha256"],
        plan=a.RULE,
        changes=pair,
        layout=z["layout"],
        code={k: sha(k) for k in CODE},
    )


def fields(arm, b):
    dest = header(arm)
    table = {}

    def add(name, path, pin):
        path = d.check(path, pin)
        table[name] = dict(
            path=os.path.relpath(path, dest.parent), sha256=pin, bytes=path.stat().st_size
        )

    def block(path, checksum, keys):
        h = d.read(path, checksum)
        for name in sorted(keys):
            part = h["files"][name]
            add(name, path.parent / part["path"], part["sha256"])
        return h

    body = block(short.header(b["arm"]), b["body"], m.PARTS)
    scanner = block(document.header("aligned"), b["camera"], m.ADDITIONS - {"changes"})
    assert scanner["eye"] == body["eye"] == sha(CAMERA) == CAMERA_SHA
    out, folder = learn.paths(arm)
    correction = d.read(out, b["changes"][arm])
    add("changes", folder / "delta.safetensors", correction["weights"])
    total = body["parameters"] + adapter.ROUTER + 16205 + 671813 + correction["job"]["parameters"]
    assert total == 19291863
    return dest, dict(
        format=m.FORMAT,
        files=table,
        arm=arm,
        eye=CAMERA_SHA,
        printed=scanner["printed"],
        alphabet=body["alphabet"],
        parameters=total,
    )


def verify(pin):
    x = d.read(OUT, pin)
    b = x["bindings"]
    assert b == binding(*b["inputs"])
    assert tuple(x["models"]) == ARMS
    for arm, info in x["models"].items():
        file, spec = fields(arm, b)
        assert d.read(file, info["sha256"]) == spec
        assert info["inventory"]["parameters"] == spec["parameters"]
    return x


def restore(report, arm, device="cpu", *, capture=False):
    entry = report["models"][arm]
    net = m.Reader.load(header(arm), entry["sha256"], device=device, capture=capture)
    assert net.inventory()["parameters"] == entry["inventory"]["parameters"]
    return net


def export(arm, b):
    file, spec = fields(arm, b)
    write(file, spec)
    pin = sha(file)
    start = perf_counter()
    net = m.Reader.load(file, pin)
    seconds = perf_counter() - start
    assert signature(net.layout) == signature(learn.layout.restore(b["layout"], "cpu"))
    body = net.lines.reader
    assert body is net.scans.net.base and len(body.layers) == 4
    assert net.lines.language.writer.writer.camera is net.scans.context.eye
    prior = read(document.scans.OUT)
    for name, module in (("locate", net.scans.detector), ("read", net.scans.camera)):
        assert signature(module) == prior["binding"]["files"][name]["final"]
    assert document.scans.o.digest(net.scans.directions) == prior["models"]["spatial"]["directions"]
    restored = learn.restore(body, arm, b["changes"][arm], b["inputs"][0])
    assert signature(restored) == signature(net.scans.net)
    info = net.inventory()
    sizes = {name: item["bytes"] for name, item in spec["files"].items()}
    sizes.update(manifest=file.stat().st_size, eye=CAMERA.stat().st_size)
    assert sizes["eye"] > 0 and all(
        Path(name).stat().st_size == cfg["bytes"] for name, cfg in spec["alphabet"].items()
    )
    table_bytes = sum(cfg["bytes"] for cfg in spec["alphabet"].values())
    return dict(
        sha256=pin,
        language=signature(body),
        vision=signature(net.scans.net),
        layout=signature(net.layout),
        under_one_percent=info["parameters"] * 100 < adapter.LARGE,
        seconds=seconds,
        inventory=info,
        files=sizes,
        alphabet_bytes=table_bytes,
        asset_bytes=table_bytes + sum(sizes.values()),
    )


def main(*pins):
    cg, t = c.setup([OUT] + [header(k) for k in ARMS], cpu=True)
    b = binding(*pins)
    reports = {}
    for arm in ARMS:
        reports[arm] = export(arm, b)
        gc.collect()
    for name in ("language", "layout", "inventory"):
        assert reports["local"][name] == reports["page"][name]
    assert reports["local"]["vision"] != reports["page"]["vision"]
    write(OUT, dict(bindings=b, models=reports, reference=adapter.LARGE, cost=c.cpu_cost(cg, t)))
    assert verify(sha(OUT))["bindings"] == b
    print("terminal", reports["page"]["inventory"]["parameters"], sha(OUT), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.umask(0o077)
    main(*sys.argv[1:])
