"""Installed CPU check. All benchmark pairs and separate public walkthrough."""

from pathlib import Path
import inspect
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import os
import resource
import subprocess
import sys

from collections import Counter
from statistics import median
import numpy as np
from . import study as s, seal, emit
from .study import c
from research.bilingual_evidence import source, write, edition, seal as original

LIST = Path("separate-files.txt")
RUNTIME = Path("equisymbol/read_separate.py")


def install(root):
    files = [Path(line.removeprefix("/")) for line in LIST.read_text().splitlines()]
    assert len(set(files)) == len(files) and RUNTIME in files
    assert Path("equisymbol/conditional_release.py") in files
    for f in files:
        assert (
            not f.is_absolute()
            and ".." not in f.parts
            and f.is_file()
            and not f.is_symlink()
        )
        out = root / f
        out.parent.mkdir(exist_ok=True, parents=True)
        os.link(f, out)
    return c.pins(files), sum(f.stat().st_size for f in files)


EXAMPLES = Path("evidence/stream-v1/printed-address")
EXAMPLE_SHA = "16064b5fe26632f38fdeea0249f251c2c018175ba1568f956cbffc4fe7855f25"
METHOD = "398fd5a8f11b0173f6f3345d2a8f3290780d390a1b79eb888e86a9697231bf5e"


def issue(batch, path, reader):
    import torch
    import cv2
    from zipfile import ZipFile
    from equisymbol import read_separate as cmd

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert Path(cmd.__file__).resolve() == Path("equisymbol/read_separate.py").resolve()
    assert "research" not in sys.modules and not torch.cuda.is_initialized()

    def clock(fn):
        start = perf_counter()
        output = fn()
        return output, perf_counter() - start

    def read(file):
        return cmd.reading.opaque(file.read_bytes())

    model, restore = clock(lambda: cmd.Reader.load("cpu"))
    assert model.pin == reader
    measurements = []
    with ZipFile(path / "test.zip") as z:
        for n, item in enumerate(batch):
            folder = path / str(n)
            raw = z.read(item["member"])
            q = item["questions"]
            yy = tuple(read(folder / f"input-{j}.eqg") for j in range(2))
            page, scene = clock(lambda: model.open(raw))
            a, alone = clock(lambda: page.ask(*q))
            b, given = clock(lambda: page.ask(*q, answers=yy))
            if n < 16:
                for x, tag in ((a, "first"), (b, "given")):
                    home = folder / tag
                    x.save(home)
                    for key in ("separated", "independent"):
                        part = getattr(x, key)
                        if part is None:
                            continue
                        assert [
                            u.digest for u in read(home / key / "both.eqg").cells
                        ] == [u.digest for u in part.cells]
                        for j, u in enumerate(part.cells, 1):
                            assert (
                                u.digest
                                == read(home / key / f"{j}.eqg").cells[0].digest
                            )
                    questions = tuple(read(home / f"question-{j}.eqg") for j in (1, 2))
                    chk = page.ask(*questions, answers=yy if x is b else (None, None))
                    assert chk.report == x.report
            measurements.append(
                dict(
                    question=a.report, corrected=b.report, times_s=[scene, alone, given]
                )
            )
    return dict(items=measurements, restore=restore)


def command(root, folder, manifest, training):
    # Run just the public package and its measured weights in a new interpreter.
    # The wrapper supplies timing and uses no research package imports.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    wrapper = (
        """import sys,resource,json
from pathlib import Path
from time import perf_counter
T=perf_counter()
"""
        + inspect.getsource(issue)
        + """
raw=json.loads(Path(sys.argv[1]).read_text())
info=issue(raw,Path(sys.argv[2]),sys.argv[3])
info["total"]=perf_counter()-T
Path(sys.argv[2],"deployed.json").write_text(json.dumps(info,allow_nan=False))
"""
    )
    start = perf_counter()
    runner = subprocess.run(
        [sys.executable, "-c", wrapper, str(manifest), str(folder), training],
        cwd=root,
        env=env,
        capture_output=True,
        timeout=900,
    )
    if runner.returncode:
        raise ValueError(
            "Isolated CPU deployment failed "
            + runner.stderr.decode(errors="replace")[-600:]
        )
    x = c.read(folder / "deployed.json")
    x["whole_s"] = perf_counter() - start
    start = perf_counter()
    # Repeat the first question using the command-line interface and its own export.
    first = folder / "0"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "equisymbol.read_separate",
            "--page-image",
            str(first / "photo"),
            "--first-glyphs",
            str(first / "first/question-1.eqg"),
            "--second-glyphs",
            str(first / "first/question-2.eqg"),
            "--out",
            str(first / "cold"),
        ],
        cwd=root,
        env=env,
        timeout=240,
        capture_output=True,
    )
    x["cold_s"] = perf_counter() - start
    x["children_peak_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if proc.returncode:
        raise ValueError(
            "Cold invocation failed " + proc.stderr.decode(errors="replace")[-600:]
        )
    assert c.read(first / "cold/reply.json") == c.read(first / "first/reply.json")
    return x


def station(root):
    doc = c.read(EXAMPLES / "examples.json", EXAMPLE_SHA)
    station = c.check(
        EXAMPLES / "sources/station.jpg", doc["images"]["station"]["sha256"]
    )
    files = c.pins([station, EXAMPLES / "examples.json"])
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    results = {}
    for lang in ("en", "zh"):
        rows = [
            r
            for r in doc["examples"]
            if r["image"] == "station" and r["key"].startswith(lang + "-")
        ][:2]
        assert len(rows) == 2
        home = s.A / "examples" / lang
        out = root / ("out-" + lang)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "equisymbol.read_separate",
                "--page-image",
                str(station.resolve()),
                "--first-text",
                rows[0]["ask"],
                "--second-text",
                rows[1]["ask"],
                "--out",
                str(out),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
            timeout=180,
        )
        meta = c.read(out / "reply.json")
        from PIL import Image

        with Image.open(station) as page:
            raw = np.asarray(page.convert("RGB"))
            for key in ("independent", "separated"):
                if meta[key] is None:
                    continue
                for i, row in enumerate(meta[key], 1):
                    original.verify_crop(raw, row, {})
                    x, y, r, b = row["box"]
                    with Image.open(out / key / f"{i}.png") as glyph:
                        assert np.array_equal(
                            raw[y:b, x:r], np.asarray(glyph.convert("RGB"))
                        )
        manifest = {**meta["files"], "reply.json": c.sha(out / "reply.json")}
        for file, h in manifest.items():
            dst = home / file
            src = c.check(out / file, h)
            if not dst.exists():
                c.install(dst, lambda fd: fd.write(src.read_bytes()))
            c.check(dst, h)
            dst.chmod(0o644)
            files[str(dst)] = h
        results[lang] = dict(keys=[x["key"] for x in rows], changed=meta["changed"])
    return results, files


def setup():
    t = c.start()
    os.umask(0o077)
    cost = c.cost(t)
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert int(cost["memory.max"]) <= 12 << 30
    if (s.A / "service.json").exists():
        raise FileExistsError("Existing replay")
    return t


def main(recount, method):
    t = setup()
    audit, b = s.read("recount", recount)
    results, h = s.read("result", audit["result"])
    assert audit["verified"]
    rows, pairs, records, m = seal.closed(results["seal"])
    assert all(p.items() <= b.items() for p in (h, m))
    text = c.check(s.A / "deployment.md", METHOD)
    assert method == METHOD
    old = c.read(emit.previous.s.path("seal"), b[str(emit.previous.s.path("seal"))])
    _, dense, _ = emit.previous.closed(b[str(emit.previous.s.path("seal"))])
    w, tc, _ = write.release(old["writer"])
    assert w == rows
    packets = write.packets(w, tc)
    with TemporaryDirectory(dir=Path(".local/stream-v1").resolve()) as scratch:
        root = Path(scratch) / "reader"
        files, total = install(root)
        folder = Path(scratch) / "app"
        folder.mkdir()
        archive = edition.original("test.zip")
        (folder / "test.zip").symlink_to(archive.resolve())
        batches = []
        with ZipFile(archive) as z:
            for n, (p, rec) in enumerate(zip(pairs, records, strict=True)):
                deck = folder / str(n)
                deck.mkdir()
                if n == 0:
                    (deck / "photo").write_bytes(z.read(rows[p[0]]["member"]))
                for j, i in enumerate(p):
                    inp = deck / f"input-{j}.eqg"
                    inp.write_bytes(packets[i])
                    c.check(inp, rec["turns"][j]["writer"])
                batches.append(
                    dict(
                        member=rows[p[0]]["member"],
                        questions=[rows[i]["question"] for i in p],
                    )
                )
        manifest = folder / "pairs.json"
        c.save(manifest, batches)
        info = command(root, folder, manifest, dense["weights"])
        clock = info["whole_s"]
        cold = info["cold_s"]
        published, examples = station(root)
    stats = Counter()
    timings = []

    def ledger():
        with ZipFile(archive) as z:
            for pair, originals, issued in zip(
                pairs, records, info["items"], strict=True
            ):
                rgb = np.asarray(source.photo(z, rows[pair[0]]))
                seen = {}
                timings.append(issued["times_s"])
                for mode in ("question", "corrected"):
                    record = issued[mode]
                    assert (
                        record["weights"] == dense["weights"] and record["mode"] == mode
                    )
                    for cue, prior in zip(
                        record["cues"], originals["turns"], strict=True
                    ):
                        assert cue["question"] == prior["question"]
                        assert cue["answer"] == (
                            prior["reply"] if mode == "corrected" else None
                        )
                    for key in ("independent", "separated"):
                        name = mode + "_" + key
                        actual = record[key]
                        expected = originals["arms"][mode][key]
                        if actual is None or expected is None:
                            assert actual == expected
                            stats[name + "_unavailable"] += 1
                            continue
                        stats[name + "_pairs"] += 1
                        compatible = True
                        for hit, target in zip(actual, expected, strict=True):
                            original.verify_crop(rgb, hit, seen)
                            stats[name + "_returned"] += 1
                            for field in ("choice", "box", "glyph"):
                                same = hit[field] == target[field]
                                stats[name + "_" + field] += same
                                compatible &= same
                        stats[name + "_unchanged"] += compatible
                yield dict(ordinals=pair, replay=issued)

    pin = c.rows(s.W / "service.jsonl.gz", ledger())
    timing = dict(
        zip(
            ("scene", "question", "corrected"),
            (median(v) for v in zip(*timings, strict=True)),
            strict=True,
        )
    )
    h = b | files | examples | s.bind(s.R / "service.py", text, LIST)
    c.verify(h)
    costs = c.cost(t)
    assert costs["wall_s"] < 7200 and int(costs["memory.swap.peak"]) == 0
    out = s.A / "service.json"
    sha = c.save(
        out,
        dict(
            stage="service",
            recount=recount,
            bindings=h,
            cost=costs,
            files=len(files),
            bytes=total,
            archive=pin,
            restore_s=info["restore"],
            whole_s=clock,
            first_cli_s=cold,
            timing_unit="seconds",
            median=timing,
            pairs=len(pairs),
            round_trips=16,
            peak_kib=info["children_peak_kib"],
            checks=dict(stats),
            examples=published,
        ),
    )
    out.chmod(0o644)
    print("service", sha, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
