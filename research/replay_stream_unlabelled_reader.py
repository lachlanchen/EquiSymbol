"""Independent one-core deployment cost from label-free PNGs through verified PNGs."""

from __future__ import annotations

from time import perf_counter
import sys

import json
from pathlib import Path
from hashlib import sha256
from base64 import b64decode
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import resource
import subprocess
import statistics
import os

from PIL import Image, ImageDraw

t0 = float(os.environ.get("INK_PROCESS_START", perf_counter()))


def h(blob):
    return sha256(blob).hexdigest()


def draw(i):
    """A repeatable multicolour drawing outside the camera's printed alphabet."""
    from radial.stream_folio import Glyph

    im = Image.new("RGBA", (31, 33), (252, 248, 239, 255))
    g = ImageDraw.Draw(im)
    g.ellipse((2, 2, 28, 30), outline=(24, 62, 109, 255), width=2)
    g.line((3, 12, 18, 3, 12, 27, 27, 20), fill=(4, 80 + i % 70, 68, 255), width=3)
    g.ellipse((i % 11 + 8, 15, i % 11 + 12, 19), fill=(201, 49, 41, 255))
    return Glyph.from_image(im)


def blank_process(arm, fit, path, out):
    import torch
    from radial.stream_unlabelled_reader import Reader
    from radial.stream_unlabelled_raster import ink, from_images
    from radial.stream_folio import Folio

    torch.set_num_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    start = perf_counter()
    reader = Reader.load(arm, fit)
    assert reader.joint is None and not torch.cuda.is_initialized()
    loaded = perf_counter()
    params = sum(p.numel() for m in (reader.eye, reader.layer) for p in m.parameters())
    assert params == 1828194
    records = []
    with ZipFile(path) as z:
        items = json.loads(z.read("items"))

        def seen(names):
            return [z.read(v) for v in names]

        for n, r in enumerate(items):
            q, p = seen(r["q"]), seen(r["p"])
            t = perf_counter()
            seq, pictures, m = ink(reader, q, p)
            dt = perf_counter() - t
            if n == 0:
                cold = perf_counter() - t0
            assert not any(k.text or k.suggested for k in seq.cells)
            m.update(index=r["index"], elapsed=dt, frames=[h(b) for b in pictures])
            records.append(m)
        end = perf_counter()
        # Replace a member of the chosen span, then run the entire selector again.
        # The probe measures conservation of unfamiliar pixels, not semantic quality.
        for m, r in zip(records, items, strict=True):
            q, p = seen(r["q"]), seen(r["p"])
            orig = from_images(p)
            j = (m["left"] + m["right"] - 1) // 2
            glyph = draw(r["index"])
            assert glyph not in orig.cells
            alt = Folio(orig.cells[:j] + (glyph,) + orig.cells[j + 1 :])
            seq, images, meta = ink(reader, q, list(alt.pages()))
            kept = meta["left"] <= j < meta["right"]
            assert kept == (glyph in seq.cells)
            m["intervention"] = dict(
                position=j,
                glyph=glyph.digest,
                kept=kept,
                same_edges=meta["coordinate"] == m["coordinate"],
                left=meta["left"],
                right=meta["right"],
                sha256=meta["sha256"],
                frames=[h(a) for a in images],
            )
    report = dict(
        parameters=params,
        restored_seconds=loaded - start,
        through_first_seconds=cold,
        elapsed_to_end=end - t0,
        elapsed_before_probes=end - loaded,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rows=records,
    )
    Path(out).write_text(json.dumps(report, allow_nan=False))


def collect(rows, arm):
    return dict(
        cases=len(rows),
        identical=sum(r["same"] for r in rows),
        altered_recovered=sum(r["intervention"]["kept"] for r in rows),
        same_after_edit=sum(r["intervention"]["same_edges"] for r in rows),
        max_probability_delta=max((r["probability_change"] for r in rows if r["same"]), default=None),
        median_seconds=statistics.median(r["elapsed"] for r in rows),
        median_select=statistics.median(r["seconds"]["select"] for r in rows),
        p95_seconds=sorted(r["elapsed"] for r in rows)[(95 * len(rows) - 1) // 100],
        total_seconds=sum(r["elapsed"] for r in rows),
        arm=arm,
    )


def main(pin, score, audit):
    from research import check_stream_attention_transfer as check
    from research.stream_legend import read, write, sha
    from research.stream_exam_kit import load_rows, save_rows
    from research.emit_stream_inline import cpu, receipt

    cg = cpu()
    trial = check.trial
    destination = trial.PUBLIC / "processor.json"
    ledger = trial.PUBLIC / "processor.jsonl.gz"
    if not __debug__ or any(p.exists() for p in (ledger, destination)):
        raise ValueError("Use the first replay")
    assert sha(check.OUT) == audit and sha(check.grade.OUT) == score
    verified, measured = read(check.OUT), read(check.grade.OUT)
    assert verified["outcome"] == score and measured["freeze"] == verified["freeze"] == pin
    rows, answers = trial.verify(pin)
    which = verified["optional"]
    assert which == measured["decision"]["option"]
    arm = which.removeprefix("student-") if which else "alone"
    fit = read(trial.CLOSURE)["bindings"]["fits"][arm]
    weights = Path(trial.fit.checked(arm, fit)["file"])
    _, joint = trial.lexicon()
    grades = list(load_rows(check.grade.LEDGER, measured["ledger"]))
    assert len(grades) == len(rows) == 3078
    with TemporaryDirectory(dir=trial.HERE) as stage:
        path = Path(stage) / "frames.zip"
        out = Path(stage) / "result.json"
        samples = []
        known = set()
        with ZipFile(path, "x") as z:

            def put(stream):
                pages = []
                for b in stream.pages():
                    name = h(b) + ".png"
                    if name not in known:
                        z.writestr(ZipInfo(name), b)
                        known.add(name)
                    pages.append(name)
                return pages

            for row, g in zip(rows, grades, strict=True):
                assert row["index"] == g["index"]
                if g["view"] == "mixed" and g["task"] == "new":
                    q, p = trial.cases.case(joint, row)
                    samples.append(dict(index=row["index"], q=put(q), p=put(p)))
            assert len(samples) == 344
            z.writestr(ZipInfo("items"), json.dumps(samples))
        t = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.replay_stream_unlabelled_reader",
                "worker",
                arm,
                fit,
                str(path),
                str(out),
            ],
            check=True,
            env={**os.environ, "INK_PROCESS_START": str(t)},
        )
        elapsed = perf_counter() - t
        run = read(out)
        table = run.pop("rows")
        for x, expected in zip(table, samples, strict=True):
            idx = x["index"]
            assert expected["index"] == idx
            ref = answers[idx]["arms"][arm]
            x["lang"] = grades[idx]["lang"]
            x["same"] = x["coordinate"] == ref["code"]
            x["probability_change"] = abs(x["probability"] - ref["probability"])
            assert h(b64decode(ref["code"])) == ref["coordinate"]
            if x["same"]:
                assert (
                    x["left"] == ref["left"]
                    and x["right"] == ref["right"]
                    and x["sha256"] == ref["sha256"]
                )
        summaries = {
            lang: collect([v for v in table if v["lang"] == lang], arm) for lang in ("en", "zh")
        }
        assert [v["cases"] for v in summaries.values()] == [192, 152]
        release = dict(
            freeze=pin,
            outcome=score,
            audit=audit,
            arm=arm,
            fit=fit,
            byte_count={
                k: p.stat().st_size for k, p in dict(eye=trial.CAMERA, selector=weights).items()
            },
            hashes={
                k: sha(p)
                for k, p in dict(
                    eye=trial.CAMERA,
                    selector=weights,
                    inputs=path,
                    script=Path(__file__),
                    raster=Path("radial/stream_unlabelled_raster.py"),
                ).items()
            },
            summaries=summaries,
            all=collect(table, arm),
            warm=collect(table[1:], arm),
            worker=run,
            wall_including_alterations=elapsed,
        )
    release.update(ledger=save_rows(ledger, table), cost=receipt(cg, t0))
    write(destination, release)
    print(sha(destination), release["all"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        blank_process(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
