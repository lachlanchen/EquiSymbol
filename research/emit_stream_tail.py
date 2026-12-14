"""Write both sets of gaps, before comparisons with clean pixels."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np
import torch

from research import emit_stream_frequency_code as heads, reserve_stream_tail as plan
from research.stream_legend import read, write, sha
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy

initial = heads.initial
HERE = "research/emit_stream_tail.py"
OUT = plan.PUB / "freeze.json"
DIR = plan.DIR / "outputs"


def bindings(pin):
    if not __debug__ or sha(plan.OUT) != pin:
        raise ValueError("Input verification failed")
    assert plan.bindings(plan.DESIGN) == read(plan.OUT)["bindings"]
    return dict(panel=pin, runtime=sha(HERE), models=heads.bindings(plan.PINS))


@torch.inference_mode()
def run(folder, panel, models, eye, painter, tiles):
    directory = folder
    directory.mkdir()
    t = initial.wall()
    indices = []
    stamps = []
    for i, x, gaps in initial.keys(panel, eye):
        indices.append(i)
        for hide in [True, False]:
            stamps.append(initial.produce(painter, x, gaps, hide).cpu())
    assert indices == list(range(len(panel)))
    when = initial.wall()
    meta = {}
    values = {"ids": np.array(indices, dtype="<i4")}
    with ZipFile(directory / initial.ART, "x") as z:
        raw = initial.record(torch.cat(stamps), "raw", indices, z)
        for k in heads.ARMS:
            fields = {}
            ink = raw
            if k != "raw":
                v, fields, meta[k] = heads.choose(k, models[k], raw, tiles, directory)
                ink = initial.record(v, k, indices, z)
            fields.update(initial.measurements(painter.names, ink, tiles.device))
            for key, data in fields.items():
                ar = data.cpu().numpy()
                assert np.isfinite(ar).all()
                values[k + "_" + key] = ar.reshape((len(indices), 2, initial.SLOTS) + ar.shape[1:])
            print(directory.name, k, initial.wall() - t, flush=True)
    np.savez(directory / initial.NPZ, **values)
    return dict(
        output=dict(
            rows=len(panel), stamps=len(raw), readout=meta, paint=when - t, read=initial.wall() - when
        ),
        files=heads.files(directory),
    )


def authenticated(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Original freeze required")
    r = read(OUT)
    assert r["bindings"] == bindings(r["bindings"]["panel"])
    assert set(r["observations"]) == set(plan.SETS)
    for mode in plan.SETS:
        assert r["observations"][mode]["files"] == heads.files(DIR / mode)
    return r


def main(pin):
    with job(0.73) as owner:
        assert owner.gpus == (0,)
        start = perf_counter()
        b = bindings(pin)
        before = energy(owner.gpus)
        if OUT.exists() or DIR.exists():
            raise FileExistsError("Preserve the earlier release")
        panels = plan.panel(pin)
        dev = owner.device
        eye = initial.training.core.Images.load(dev)
        painter = initial.training.restore_painter(dev)
        tiles = initial.fetch_bank(dev).tiles
        models = heads.load(plan.PINS, dev)
        with TemporaryDirectory(dir=plan.DIR) as temp:
            folder = Path(temp) / "outputs"
            folder.mkdir()
            results = {
                mode: run(folder / mode, panels[mode], models, eye, painter, tiles) for mode in plan.SETS
            }
            assert b == bindings(pin)
            after = energy(owner.gpus)
            cost = resources(start)
            assert (
                not cost["swap"] and cost["wall_seconds"] <= 1800 and cost["cgroup_peak"] <= 15 * 2**30
            )
            assert cost["allocated"] <= 18 * 2**30
            folder.rename(DIR)
            write(OUT, dict(bindings=b, observations=results, begin=before, end=after, cost=cost))
        print(sha(OUT), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
