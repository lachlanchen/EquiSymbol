"""Capture complete visual outputs without opening the run boundaries or names."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import sys

from radial import stream_run_camera as cam, stream_sign_sensor
from radial.stream_folio import Folio
from radial.stream_one_sign import original
from research import train_stream_run_camera as fitting
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

source = fitting.material.enrol
PIN = fitting.material.SOURCES
DIR = source.DIR / "replies"
OUT = source.PUB / "freeze.json"
ASSETS = (
    "research/emit_stream_run_camera.py",
    "radial/stream_run_camera.py",
    "radial/stream_ink_crossings.py",
    "radial/stream_sign_sensor.py",
    "radial/glyph_input.py",
    "radial/stream_image_input.py",
    "radial/stream_folio.py",
    "radial/stream_open_print.py",
)


def locked(pin):
    data, new = fitting.verify(pin)
    base = stream_sign_sensor.load(decision=source.EARLIER)
    assert data["bindings"]["tests"] == PIN
    fresh = cam.RunInput(base, new)
    code = {f: sha(f) for f in ASSETS}
    b = dict(
        model=pin,
        original=source.EARLIER,
        calibration=data["cal"],
        source=PIN,
        weight=data["weights"],
        threshold=new.threshold,
        page=base.release,
        single=base.sensor.weight_sha,
        veto=base.limit,
        code=code,
    )
    return b, base, fresh


def frames(page, archive):
    if not len(page):
        return []
    values = list(page.pages(columns=min(16, len(page))))
    assert Folio.join(values) == page
    records = []
    for raw in values:
        name = source.sign.h(raw) + ".png"
        if name not in archive.NameToInfo:
            archive.writestr(ZipInfo(name), raw)
        else:
            assert raw == archive.read(name)
        records.append(name)
    return records


def verify_frames(row, z, im):
    if not row["frames"]:
        assert row["length"] == 0
        return
    payload = []
    for f in row["frames"]:
        raw = z.read(f)
        assert source.sign.h(raw) + ".png" == f
        payload.append(raw)
    result = Folio.join(payload)
    assert len(result) == row["length"] == len(row["boxes"])
    assert result.fingerprint == row["cells"]
    if row["mode"] in ("run", "whole"):
        for box, g in zip(row["boxes"], result.cells, strict=True):
            assert im.crop(tuple(box)).tobytes() == g.rgba
        recovered = (
            cam.join(result, bool(row["axis"])) if row["mode"] == "run" else result.cells[0].original()
        )
        assert recovered.size == im.size and recovered.tobytes() == im.tobytes()


def observation(engine, b, archive, im):
    start = perf_counter()
    try:
        out, detail = engine.part(b)
    except (ValueError, ArithmeticError) as e:
        # Preserve the error class and count the source in all denominators.
        return dict(
            mode="error",
            length=0,
            boxes=[],
            frames=[],
            seconds=perf_counter() - start,
            error=e.__class__.__name__,
        )
    latency = perf_counter() - start
    assert detail["source"] == source.sign.h(b) and tuple(detail["size"]) == im.size
    box = [list(map(int, q)) if q is not None else None for q in detail["boxes"]]
    row = dict(
        mode=detail["mode"],
        length=len(out),
        boxes=box,
        frames=frames(out, archive),
        cells=out.fingerprint,
        seconds=latency,
        rotation=int(detail["turns"]),
        angle=float(detail["skew"]),
        single=float(detail["whole_probability"]),
        crossings=detail.get("whole_crossings"),
        probability=detail.get("run_probability"),
        axis=detail.get("run_axis"),
    )
    verify_frames(row, archive, im)
    return row


def equal(size, n, v):
    axis = int(v)
    w = size[axis]
    if w < n:
        return []
    points = tuple((j * w + n // 2) // n for j in range(1, n))
    return [list(b) for b in cam.rectangles(size, v, points)]


def aspect(size):
    x, y = size
    v = y > x
    n = min(cam.LIMIT, max(2, int(max(x, y) / min(x, y) + 0.5)))
    return equal(size, n, v)


def results(base, engine, archive):
    for row, data in source.inputs(PIN):
        im = original(data)
        outputs = {}
        order = ("old", "new") if row["id"] % 2 == 0 else ("new", "old")
        for name in order:
            outputs[name] = observation(base if name == "old" else engine, data, archive, im)
        q = outputs["new"]
        if outputs["old"]["mode"] == "whole":
            assert q["mode"] == "whole" and q["cells"] == outputs["old"]["cells"]
        outputs["equal"] = (
            equal(im.size, q["length"], bool(q["axis"])) if q["mode"] == "run" else q["boxes"]
        )
        outputs["aspect"] = aspect(im.size)
        if row["id"] % 200 == 0:
            print("runs", row["id"], flush=True)
        yield dict(id=row["id"], source=row["source"], **outputs)


def stability(engine):
    # The full reader below an unchanged decision is not invoked again on long pages.
    r = source.restore(PIN)
    manifest = load_rows(source.DATA / "controls.jsonl.gz", r["files"]["controls.jsonl.gz"])
    for row, (kind, i, data) in zip(manifest, source.controls(), strict=True):
        assert row["source"] == source.sign.h(data) and row["origin"] == kind and row["index"] == i
        start = perf_counter()
        im = original(data)
        choice = cam.decide(engine.sensor, engine.limit, im)
        proposal = None if choice.kept else engine.reader.plan(im)
        yield dict(
            **row,
            seconds=perf_counter() - start,
            kept=choice.kept,
            proposed=0 if not proposal else proposal.count,
            confidence=None if not proposal else proposal.confidence,
        )


def main(pin):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or OUT.exists() or DIR.exists():
        raise ValueError("Existing outputs")
    bindings, base, engine = locked(pin)
    with TemporaryDirectory(dir=source.DIR) as d:
        folder = Path(d) / "replies"
        folder.mkdir()
        with ZipFile(folder / "frames.zip", "x") as archive:
            save_rows(folder / "items.jsonl.gz", results(base, engine, archive))
        save_rows(folder / "pages.jsonl.gz", stability(engine))
        assert sha(fitting.OUT) == pin and bindings["code"] == {f: sha(f) for f in ASSETS}
        files = {p.name: sha(p) for p in sorted(folder.iterdir())}
        folder.rename(DIR)
        write(OUT, dict(bindings=bindings, files=files, cost=receipt(cg, start)))
        print(OUT, sha(OUT), flush=True)


def check(pin):
    if not __debug__ or not pin or sha(OUT) != pin:
        raise ValueError("Require external output digest")
    rec = read(OUT)
    b = rec["bindings"]
    assert b["source"] == PIN and sha(fitting.OUT) == b["model"]
    assert b["weight"] == sha(fitting.FROZEN) and b["code"] == {f: sha(f) for f in ASSETS}
    for name, h in rec["files"].items():
        assert sha(DIR / name) == h
    return rec


if __name__ == "__main__":
    main(*sys.argv[1:])
