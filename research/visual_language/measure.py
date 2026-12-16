"""Reread each original document from bytes using only a compiled printer and the frozen model."""

from __future__ import annotations

import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.visual_cache import compile_reader
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from research.visual_reading import emit as base
from . import cache

ORIGINAL = base.STUDIES["new"]
STUDY = base.Study("new", cache.PUBLIC, cache.PRIVATE, ORIGINAL.names, ORIGINAL.views)


def bind(pin, compiled):
    evidence = base.closed(ORIGINAL, pin)
    optical = cache.audit(compiled)
    return dict(
        original=pin,
        table=compiled,
        weights=optical["table"],
        binding=evidence["bindings"],
        code=sha(__file__),
    )


def frozen(pin):
    if not __debug__ or sha(STUDY.freeze) != pin:
        raise ValueError("Supply the authenticated replay release")
    evidence = read(STUDY.freeze)
    b = evidence["bindings"]
    assert b == bind(b["original"], b["table"])
    assert evidence["files"] == {p: sha(STUDY.archive / p) for p in base.FILES}
    assert evidence["calls"] == 10240 and evidence["timed"] == 1536
    return evidence


def reload(b, camera, device):
    spec = b["binding"]
    reader, writer = base.model_files()
    model = base.VisualLanguage.load(
        reader, spec["reader"], writer, spec["writer"], arm="shared", device=device
    )
    extra = None if camera == "local" else (base.fit.paths(camera)[1], spec["cameras"][camera])
    model = compile_reader(model, cache.PATH, b["weights"], camera=extra)
    info = model.inventory()
    assert info["optical_table"] == b["weights"]
    assert info["camera_file"] == spec["cameras"][camera] and info["camera_mode"] == camera
    return model, info


@torch.inference_mode()
def main(pin, compiled):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if STUDY.archive.exists() or STUDY.freeze.exists():
        raise FileExistsError("Retain original compiled paths")
    b = bind(pin, compiled)
    prior = read(ORIGINAL.freeze)
    with base.train.job(0.68) as owner, TemporaryDirectory(dir=STUDY.private) as tmp:
        assert owner.world == 1
        device = owner.device
        folder = Path(tmp)
        # Reuse only the immutable encoded inputs, never an earlier prediction.
        (folder / "pages.zip").hardlink_to(ORIGINAL.archive / "pages.zip")
        press, docs, photos = base.enrollment(STUDY)
        before = base.train.energy(owner.gpus)
        rows = []
        timing = []
        meta = {}
        with ZipFile(folder / "pages.zip") as pages, ZipFile(
            folder / "answers.zip", "x", compression=ZIP_DEFLATED
        ) as out, ZipFile(folder / "crops.zip", "x", compression=ZIP_DEFLATED) as crops:
            archives = pages, crops, out, set(), set()
            for camera in STUDY.names:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                begin = perf_counter()
                m, stats = reload(b, camera, device)
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - begin
                assert base.hash_cells(m.layer.eye.register) == prior["register"]
                ordinary = prior["models"][camera]["inventory"]
                for field in (
                    "camera_file",
                    "reader_weights",
                    "writer_weights",
                    "total",
                    "learned_bytes",
                    "locked",
                ):
                    assert ordinary[field] == stats[field]
                first = base.train.energy(owner.gpus)
                part = base.run(STUDY, m, camera, device, press, docs, photos, archives, start, timing)
                stop = base.train.energy(owner.gpus)
                cost = base.train.guard(start)
                meta[camera] = dict(
                    load=elapsed,
                    inventory=stats,
                    calls=len(part),
                    energy=[first, stop],
                    peak=cost["allocated"],
                    reserved=cost["reserved"],
                    queried=m.context.queries,
                    pictures=m.context.pictures,
                    new=m.context.new,
                )
                print("replayed", camera, len(part), m.context.new, round(elapsed, 2), flush=True)
                rows.extend(part)
                del m
        assert len(rows) == 10240 and len(timing) == 1536
        save_rows(folder / "calls.gz", rows)
        save_rows(folder / "clock.gz", timing)
        assert bind(pin, compiled) == b
        costs = base.train.guard(start)
        assert costs["wall_seconds"] < 5400
        proof = dict(
            bindings=b,
            models=meta,
            register=prior["register"],
            calls=len(rows),
            timed=len(timing),
            before=before,
            files={k: sha(folder / k) for k in base.FILES},
            cost=costs,
        )
        folder.rename(STUDY.archive)
        write(STUDY.freeze, proof)
        print("frozen", sha(STUDY.freeze), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
