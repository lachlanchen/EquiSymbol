"""Authenticate and record every masked-learning response before any grade."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import sys
import gc

import torch

from equisymbol import layout_camera as compatible
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.visual_language import measure, cache, parity
from research.visual_reading import emit as base
from . import train, learning

PRIOR = measure.ORIGINAL
OUT = train.PUBLIC / "freeze.json"
FILES = ("answers.zip", "crops.zip", "clock.gz", "calls.gz")
CODE = (
    "research/missing_evidence/emit.py",
    "research/visual_language/measure.py",
    "equisymbol/visual_cache.py",
    "equisymbol/layout_camera.py",
    "equisymbol/continuation_camera.py",
    "research/visual_reading/emit.py",
    "research/visual_language/parity.py",
)


def study(arm):
    if arm not in learning.ARMS:
        raise ValueError(arm)
    return base.Study("new", train.PUBLIC, train.PRIVATE / arm, ("joint",), (*PRIOR.views, "glyph"))


def bind(trial, early, missing, original, grades, compiled, reuse):
    if not __debug__ or sha(train.TRIAL) != trial or sha(parity.OUT) != reuse:
        raise ValueError("Training or timing source changed")
    plan = read(train.TRIAL)
    info = parity.before(grades, original)
    previous = read(parity.OUT)
    assert previous["baseline"] == grades and previous["code"] == sha(parity.__file__)
    package = measure.frozen(compiled)
    assert previous["freeze"] == compiled and package["bindings"]["original"] == original
    spec = package["bindings"]["binding"]
    assert (
        spec["reader"]
        == plan["bindings"]["weights"]
        == info["models"]["joint"]["inventory"]["reader_weights"]
    )
    assert plan["admitted"] and plan["total"] == 20954
    assert plan["bindings"] == train.bindings(plan["bindings"]["geometry"], plan["bindings"]["parent"])
    fits = {}
    for arm, pin in zip(learning.ARMS, (early, missing), strict=True):
        out, folder = train.paths(arm)
        if sha(out) != pin:
            raise ValueError("Missing complete training result")
        f = read(out)
        assert f["job"]["trial"] == trial and f["job"]["arm"] == arm
        assert f["origin"] == spec["reader"] and f["step"] == plan["total"] > 0
        assert (
            sha(folder / "weights.safetensors") == f["weights"]
            and sha(folder / "history.json") == f["history"]
        )
        fits[arm] = dict(receipt=pin, reader=f["weights"])
    return dict(
        inputs=[trial, early, missing, original, grades, compiled, reuse],
        fits=fits,
        common=compatible.certificate(base.model_files()[0], spec["reader"]),
        camera=spec["cameras"]["joint"],
        writer=spec["writer"],
        reuse=bool(previous["delivery"]["reuse"]["joint"]),
        table=package["bindings"]["weights"],
        code={p: sha(p) for p in CODE},
    )


def load(b, arm, device):
    spec = b["fits"][arm]
    path = train.paths(arm)[1] / "weights.safetensors"
    model = base.VisualLanguage.load(
        path, spec["reader"], base.model_files()[1], b["writer"], arm="shared", device=device
    )
    channel = (base.fit.paths("joint")[1], b["camera"])
    table = (cache.PATH, b["table"]) if b["reuse"] else None
    model = compatible.attached(model, b["common"], channel, table=table)
    assert learning.stationary(model.context.layer) == read(train.TRIAL)["measure"]["stationary"]
    assert model.layer.eye.training_context == b["common"]["parent"]
    inventory = model.inventory()
    assert inventory["locked"] and inventory["total"] == 21_156_826
    assert inventory["camera_mode"] == "joint" and inventory["camera_file"] == b["camera"]
    assert inventory["reader_weights"] == spec["reader"] and inventory["writer_weights"] == b["writer"]
    if b["reuse"]:
        assert inventory["optical_table"] == b["table"]
    return model, inventory


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require both continuations")
    rel = read(OUT)
    assert rel["bindings"] == bind(*rel["bindings"]["inputs"])
    for arm in learning.ARMS:
        record = rel["models"][arm]
        root = study(arm).archive
        assert record["files"] == {f: sha(root / f) for f in FILES}
        assert record["calls"] == 6144 and record["timed"] == 768
    return rel


def run_one(arm, b, t, device, prior, material, folder, gpus):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    model, inventory = load(b, arm, device)
    torch.cuda.synchronize(device)
    loadtime = perf_counter() - start
    assert base.hash_cells(model.layer.eye.register) == prior["register"]
    same = prior["models"]["joint"]["inventory"]
    for field in ("locked", "camera_file", "writer_weights", "total", "learned_bytes"):
        assert inventory[field] == same[field]
    print("ready", arm, round(loadtime, 2), flush=True)
    timing = []
    with ExitStack() as stack:

        def opened(f, writing):
            return stack.enter_context(ZipFile(f, "x" if writing else "r", compression=ZIP_DEFLATED))

        files = (
            opened(PRIOR.archive / "pages.zip", False),
            opened(folder / "crops.zip", True),
            opened(folder / "answers.zip", True),
            set(),
            set(),
        )
        begin = base.train.energy(gpus)
        rows = base.run(study(arm), model, "joint", device, *material, files, t, timing)
        end = base.train.energy(gpus)
    assert len(rows) == 6144 and len(timing) == 768
    for name, values in (("calls.gz", rows), ("clock.gz", timing)):
        h = save_rows(folder / name, values)
        assert values == list(load_rows(folder / name, h))
    costs = base.train.guard(t)
    assert costs["wall_seconds"] < 7200
    return dict(
        load=loadtime,
        inventory=inventory,
        calls=len(rows),
        timed=len(timing),
        failures=dict(Counter(r["reply"]["error"] or "returned" for r in rows)),
        energy=[begin, end],
        peak=costs["allocated"],
        reserved=costs["reserved"],
        files={k: sha(folder / k) for k in FILES},
    )


@torch.inference_mode()
def main(*pins):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if OUT.exists() or any(study(arm).archive.exists() for arm in learning.ARMS):
        raise FileExistsError("Keep both sets of original replies")
    b = bind(*pins)
    prior = read(PRIOR.freeze)
    records = {}
    with base.train.job(0.68) as owner, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert owner.world == 1
        material = base.enrollment(PRIOR)
        begin = base.train.energy(owner.gpus)
        for arm in learning.ARMS:
            folder = Path(tmp) / arm
            folder.mkdir()
            records[arm] = run_one(arm, b, t, owner.device, prior, material, folder, owner.gpus)
        assert b == bind(*pins)
        costs = base.train.guard(t)
        assert costs["wall_seconds"] < 7200
        result = dict(
            bindings=b,
            models=records,
            register=prior["register"],
            pages=prior["files"]["pages.zip"],
            before=begin,
            cost=costs,
        )
        for arm in learning.ARMS:
            (Path(tmp) / arm).rename(study(arm).archive)
        write(OUT, result)
        print("frozen", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
