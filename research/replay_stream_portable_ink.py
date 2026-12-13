"""Single-CPU deployment costs and reversible image checks for the path-selected weights."""

from collections import defaultdict
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time


from radial import stream_portable_ink as app
from radial.stream_feature_carrier import Plane
from radial.stream_fast_field import compiled
from research import export_stream_portable_ink as profiles
from research import replay_stream_writing_camera as before
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

PACKAGE = Path("evidence/stream-v1/assistant/package.json")
PACKAGE_SHA = "731e0e21ccaf0ccb2af08dc2229649c5fc803c1b70058784c5fe3d49798bf390"
DENSE_SHA = "8ce3fc034cd3a7682d5ddd3049cb8e029036bfff2564581837bdc2a61d209048"
RESULT = profiles.RELEASE.with_name("deployment.json")


def command(raw, card, bridge, fast):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        p = d / "sample.png"
        p.write_bytes(raw)
        cmd = [
            "/usr/bin/time",
            "-f",
            "%M",
            "-o",
            str(d / "rss"),
            sys.executable,
            "-m",
            "radial.stream_portable_ink",
            str(p),
            "--camera",
            card["file"],
            card["sha256"],
            "--out-dir",
            str(d / "reply"),
        ]
        t = time.perf_counter()
        r = subprocess.run(cmd + (["--fast"] if fast else []), stdout=subprocess.PIPE, check=True)
        wall = time.perf_counter() - t
        actual = json.loads(r.stdout)
        expected, files = app.base.read(raw, False, bridge)
        assert (
            actual
            == json.loads((d / "reply" / "result.json").read_text())
            == json.loads(json.dumps(expected))
        )
        for k, v in files.items():
            assert actual["files"][k] == sha256(v).hexdigest() == sha(d / "reply" / k)
        return dict(seconds=wall, peak_kib=int((d / "rss").read_text()), files=actual["files"])


def run(profile):
    start = time.perf_counter()
    cg = cpu()
    assert __debug__ and not RESULT.exists() and sha(PACKAGE) == PACKAGE_SHA
    options = profiles.verify(profile)
    fam = profiles.old.recover(DENSE_SHA)
    panel, meta, raw = before.material()
    assert len(panel) == 64
    new = profiles.grade.observed
    ext = read(profiles.grade.RESULT)
    assert sha(new.FREEZE) == ext["freeze"]
    ordinary = read(before.FREEZE)
    assert ordinary["pins"]["option"] == fam["option"]
    small = read(new.FREEZE)
    files = dict(
        shared=(new.OUT, small["rows"]),
        faces=(before.answers("faces"), ordinary["models"]["faces"]["file"]),
    )
    models = dict(shared=options["profile"], faces=fam["profiles"]["faces"])
    actual, report = {}, {}
    for family, card in models.items():
        trace = {r["i"]: r for r in load_rows(*files[family]) if r["i"] in panel}
        assert set(trace) == set(panel)
        for flag in (False, True):
            name = family + ("_fast" if flag else "")
            t = time.perf_counter()
            cam = app.load(card["file"], card["sha256"], fast=flag)
            dt = time.perf_counter() - t
            actual[name] = cam
            labels = {c: i for i, c in enumerate(cam.camera.reader.letters)}
            stats = before.stats(
                [before.recognition(cam, im, labels, trace[i]) for i, im in panel.items()]
            )
            extra = []
            for im in before.supplements():
                p, eye, a, b = before.exact(cam, im)
                extra.append(dict(blank=p.blank, wire=a, png=b, status=eye.decision))
            assert [r["blank"] for r in extra] == [False, True]
            cold = command(raw, card, cam, flag)
            report[name] = dict(
                loaded=dt,
                gpu_comparison=stats,
                additional=extra,
                cold=cold,
                measurements=defaultdict(list),
            )
            if flag:
                assert (
                    stats == report[family]["gpu_comparison"]
                    and cold["files"] == report[family]["cold"]["files"]
                )
            print(name, round(dt, 4), stats, flush=True)
    samples = list(panel.values())
    hashes = {}
    for rep in range(5):
        for name in list(actual)[:: (-1) ** rep]:
            gc.collect()
            b = actual[name]
            t = time.perf_counter()
            direct = [b.camera.reader.read(y, field=True) for y in samples]
            a = time.perf_counter()
            tape = [Plane.from_field(b.camera.forward(y)).to_bytes() for y in samples]
            r = time.perf_counter()
            readout = [b.inspect(y)[1].reading for y in tape]
            j = time.perf_counter()
            digest = sha256()
            for view, wire, ans, pic in zip(direct, tape, readout, samples, strict=True):
                assert view.glyph.rgba == ans.glyph.rgba == pic.convert("RGBA").tobytes()
                assert (view.text, view.decision, view.guesses) == (ans.text, ans.decision, ans.guesses)
                digest.update(sha256(wire).digest())
                if view.field is not None:
                    digest.update(view.field.numpy().tobytes())
            h = digest.hexdigest()
            assert h == hashes.setdefault(name.split("_")[0], h)
            for key, value in zip(
                ["ordinary", "capture", "inspect"], [a - t, r - a, j - r], strict=True
            ):
                report[name]["measurements"][key].append(value)
        print("pass", rep + 1, flush=True)
    for name, v in report.items():
        v["median_ms_per_image"] = {
            k: 1000 * median(q) / len(samples) for k, q in v["measurements"].items()
        }
    sizes = read(PACKAGE)["sizes"]
    totals = {
        f: dict(
            language=z["language"],
            with_optics=z["deployed"],
            **{k: z["deployed"] + a["deployed"] for k, a in models.items()},
        )
        for f, z in sizes.items()
    }
    assert time.perf_counter() - start < 3600
    write(
        RESULT,
        dict(
            code=sha(__file__),
            chain=profile,
            dense=DENSE_SHA,
            package=PACKAGE_SHA,
            models=models,
            assets=totals,
            compiler=compiled()[1],
            original=sha(before.__file__),
            sources=[meta[i]["source"] for i in panel],
            n=len(samples),
            benchmarks=report,
            field_packet_hashes=hashes,
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
