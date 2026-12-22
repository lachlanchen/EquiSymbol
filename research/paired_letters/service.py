"""Repeat the twelve installation cases using the new shared phrase matrix."""

from __future__ import annotations
import sys
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import torch
from safetensors.torch import save
from equisymbol import write_paired as app, write_phrase as old
from research.writing_phrases import service as fixture, portable
from . import study as s, seal
from .study import c


def setting(study):
    models = {}
    for table in (False, True):
        start = perf_counter()
        reader = app.Reader.load(s.W, study=study, with_table=table)
        dt = perf_counter() - start
        tag = "comparison" if table else "deployed"
        assets = [reader.encoded] + [x for e in reader.eyes for x in e]
        storage = {
            x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in assets
        }
        assert len(storage) == 4
        costs = dict(
            restore_s=dt,
            parameters=reader.writer.inventory(),
            tensor_bytes=sum(
                q.numel() * q.element_size()
                for q in reader.writer.state_dict().values()
            ),
            encoded_bytes=sum(storage.values()),
            phrase_cache=reader.eyes[0].phrases.numel() * 4,
        )
        models[tag] = (reader, costs)
    return models


def reproduce(reader, specs, where):
    where.mkdir()
    questions = [(j["question"], j["expected"], j["bank"]) for j in specs]
    report = fixture.sample(reader, questions, where)
    files = {
        str(p.relative_to(where)): c.sha(p) for p in where.rglob("*") if p.is_file()
    }
    summary = {
        k: {
            key: sum(bool(q["routes"][k].get(key)) for q in report[:10])
            for key in ("found", "right", "offered")
        }
        for k in fixture.lines.METHODS
    }
    return report, files, summary


def export(pin):
    t = s.begin("portable")
    spec, b = s.read("service", pin)
    if not spec["eligible"]:
        raise ValueError("Compact release criterion failed")
    if app.HOME.exists():
        raise FileExistsError(app.HOME)
    data = old.read_state(s.MODEL, False)
    if old.checksum(data) != spec["model"]["retained"]:
        raise ValueError("Different writer")
    with TemporaryDirectory(dir=app.HOME.parent) as tmp:
        target = Path(tmp) / "release"
        file = target / "writer.safetensors"
        key = c.install(file, lambda f: f.write(save(data)))
        reader = app.Reader.load(target)
        cases, files, summary = reproduce(reader, spec["cases"], Path(tmp) / "examples")
        if (
            portable.same(cases) != portable.same(spec["cases"])
            or summary != spec["totals"]
            or files != spec["files"]
        ):
            raise ValueError("Output mismatch")
        target.chmod(0o755)
        file.chmod(0o644)
        weight = file.stat().st_size
        target.rename(app.HOME)
    s.save(
        "portable",
        t,
        b,
        service=pin,
        files={"writer.safetensors": key},
        matched=len(files),
        weight_bytes=weight,
        book_bytes=app.BOOK.stat().st_size,
        atlas_bytes=(old.read_gap.ROOT / "atlas.npz").stat().st_size,
        parameters=reader.writer.inventory(),
    )


def main(stage, pin):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if stage == "portable":
        return export(pin)
    if stage != "service":
        raise ValueError(stage)
    t = s.begin("service")
    post, b = s.read("recount", pin)
    report, kk = s.read("result", post["result"])
    bounds, (trained, _, _, _) = seal.admit(report["seal"])
    oldspec, last = s.previous.load("service", s.FORMER_CLI)
    b |= (
        kk
        | bounds
        | last
        | s.bind(
            s.R / "service.py",
            s.previous.D / "portable.py",
            "equisymbol/write_paired.py",
            app.BOOK.relative_to(app.BASE),
        )
    )
    c.check(s.MODEL, trained[0]["weights"])
    portable.no_rows(app.BOOK)
    study = oldspec["model"] | dict(
        complete=trained[0]["learned"],
        retained=old.checksum(old.read_state(s.MODEL, False)),
    )
    models = setting(study)
    specs = oldspec["cases"]
    assert len(specs) == 12
    timing = fixture.runtime(
        models, [(j["question"], j["expected"]) for j in specs[:10]]
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        path = Path(tmp) / "examples"
        reports, files, totals = reproduce(models["deployed"][0], specs, path)
        for name, key in files.items():
            c.check(path / name, key)
        path.rename(s.W / "examples")
    s.save(
        "service",
        t,
        b,
        recount=pin,
        eligible=report["gates"]["offer"],
        model=study,
        files=files,
        cases=reports,
        totals=totals,
        timing=timing,
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
