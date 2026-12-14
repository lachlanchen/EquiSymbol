"""Emit the actual cut pixels first. Geometry and targets are not inputs."""

from __future__ import annotations
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

from radial import stream_mark_line as layer, stream_sign_sensor
from radial.stream_ink_crossings import decide
from radial.stream_one_sign import original
from research import reserve_stream_axis as source, train_stream_axis as fit
from research import emit_stream_run_camera as earlier
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

OUT = source.PUBLIC / "freeze.json"
DIR = source.PRIVATE / "replies"
CODE = (
    *earlier.ASSETS,
    "research/emit_stream_axis.py",
    "radial/stream_mark_line.py",
    "tests/test_stream_mark_line.py",
)
SETS = ("repeat", "additional")


def restore(pin):
    model, head = fit.verify(pin)
    base = stream_sign_sensor.load(decision=source.roster.EARLIER)
    previous = earlier.check(source.EVIDENCE)
    assert base.sensor.weight_sha == previous["bindings"]["single"]
    assert base.limit == previous["bindings"]["veto"] == 19
    assert base.release == previous["bindings"]["page"]
    bind = dict(
        model=pin,
        examples=model["bindings"]["examples"],
        weight=model["weights"],
        rule=source.POLICY,
        calibrated=head.threshold,
        previous=source.EVIDENCE,
        initial=source.roster.EARLIER,
        single=base.sensor.weight_sha,
        page=base.release,
        veto=base.limit,
        code={k: sha(k) for k in CODE},
    )
    return bind, base, head, previous


def choose(camera, head, im):
    t = perf_counter()
    keep = decide(camera.sensor, camera.limit, im)
    p = None if keep.kept else head.plan(im)
    if p and p.count and not all(map(layer.valid, p.boxes(im.size))):
        raise ValueError("Out-of-bounds proposal in registered panel")
    width = p.count if p else 0
    first = perf_counter()
    values = layer.inspect(im, p, camera.limit) if width else ()
    allow = layer.admissible(values, camera.limit)
    second = perf_counter()
    strict = allow and layer.singletons(im, p, camera.sensor)
    elapsed = perf_counter()
    d = dict(
        whole=keep.kept,
        proposal=width,
        confidence=p.confidence if p else None,
        levels=values,
        checks=dict(corrected=bool(width), checked=allow, strict=strict),
        seconds=dict(corrected=first - t, checked=second - t, strict=elapsed - t),
    )
    return p, d


def records(cohort, pin, base, head, previous, z):
    new = cohort == "additional"
    cases = source.inputs(pin) if new else source.roster.inputs(earlier.PIN)
    archive = (
        repeat(None)
        if new
        else load_rows(earlier.DIR / "items.jsonl.gz", previous["files"]["items.jsonl.gz"])
    )
    camera = layer.mount(base, head, "corrected")
    arms = {key: layer.mount(base, head, key) for key in layer.METHODS[1:]}
    visited = 0
    # Avoid a redundant expensive fallback only on a byte-identical old input.
    for i, (meta, data) in enumerate(cases):
        im = original(data)
        entry = next(archive)
        if entry is None:
            baseline = earlier.observation(base, data, z, im)
        else:
            assert meta["source"] == entry["source"] and entry["id"] == i
            baseline = entry["old"]
        p, info = choose(base, head, im)
        split = None
        if info["proposal"]:
            split = earlier.observation(camera, data, z, im)
            assert split["mode"] == "run" and split["length"] == p.count and split["axis"] == p.axis
            assert [list(b) for b in p.boxes(im.size)] == split["boxes"] and split[
                "probability"
            ] == p.confidence
            info["seconds"]["corrected"] = split["seconds"]
            # Every accepted conditional path must return the same physical folio.
            for tag, reader in arms.items():
                if info["checks"][tag]:
                    arrival = perf_counter()
                    cells, measure = reader.part(data)
                    info["seconds"][tag] = perf_counter() - arrival
                    assert measure["mode"] == "run" and cells.fingerprint == split["cells"]
                else:
                    assert reader.reader.plan(im).count == 0
        if info["whole"]:
            assert not info["proposal"] and baseline["mode"] == "whole"
        assert i == meta["id"] and (baseline["mode"] == "whole") == info["whole"]
        if i % 256 == 0:
            print(cohort, i, flush=True)
        visited += 1
        yield dict(id=i, source=meta["source"], old=baseline, run=split, **info)
    if not new:
        assert next(archive, None) is None
    assert visited == (
        read(source.SOURCE)["extra"]["cases"] if new else read(source.roster.OUT)["cases"]
    )


def stability(base, head):
    r = source.roster.restore(earlier.PIN)
    manifest = load_rows(source.roster.DATA / "controls.jsonl.gz", r["files"]["controls.jsonl.gz"])
    for row, (kind, i, data) in zip(manifest, source.roster.controls(), strict=True):
        assert row["source"] == source.sign.h(data) and row["origin"] == kind and row["index"] == i
        _, info = choose(base, head, original(data))
        yield dict(**row, **info)


def main(pin):
    t = perf_counter()
    root = cpu()
    if not __debug__ or DIR.exists() or OUT.exists():
        raise FileExistsError("Retain originals")
    bind, camera, head, previous = restore(pin)
    with TemporaryDirectory(dir=source.PRIVATE) as tmp:
        folder = Path(tmp) / "replies"
        folder.mkdir()
        with ZipFile(folder / "frames.zip", "x") as z:
            for cohort in SETS:
                save_rows(
                    folder / (cohort + ".jsonl.gz"),
                    records(cohort, bind["examples"], camera, head, previous, z),
                )
        save_rows(folder / "stability.jsonl.gz", stability(camera, head))
        assert bind == restore(pin)[0]
        files = {q.name: sha(q) for q in sorted(folder.iterdir())}
        cost = receipt(root, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 7200
        folder.rename(DIR)
        write(OUT, dict(bindings=bind, files=files, cost=cost))
        print(OUT, sha(OUT), cost)


def check(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("External joint output seal required")
    r = read(OUT)
    expected = r["bindings"]
    if expected != restore(expected["model"])[0] or any(
        sha(DIR / f) != v for f, v in r["files"].items()
    ):
        raise ValueError("Incomplete joint output")
    return r


if __name__ == "__main__":
    main(*sys.argv[1:])
