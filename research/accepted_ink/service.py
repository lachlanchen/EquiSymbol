"""Installed CPU check. Keep images, questions, recovered pixels and case data private."""

from pathlib import Path
import inspect
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import os
import resource
import subprocess
import sys

from . import study as s, seal
from research.surface_decision import timing, seal as origin
from research.conditional_ink import service as parent, seal as previous
from .study import c
from research.bilingual_evidence import edition

LIST = Path("accepted-files.txt")
RUNTIME = Path("equisymbol/read_accepted.py")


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


def issue(batch, path, reader):
    import cv2
    from PIL import Image
    import torch
    from equisymbol import read_accepted as cmd
    from equisymbol.visual_dialogue import reading
    from radial.ilm.tokens import vocabulary, Pieces

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert "research" not in sys.modules and not torch.cuda.is_initialized()
    assert Path(cmd.__file__).resolve() == Path("equisymbol/read_accepted.py").resolve()

    def clock(fn):
        start = perf_counter()
        result = fn()
        return result, perf_counter() - start

    obj, load_s = clock(lambda: cmd.Reader.load("cpu"))
    assert obj.pin == reader
    cases = []
    for i, q in enumerate(batch):
        folder = path / str(i)
        raw = (folder / "photo").read_bytes()
        opened, setup = clock(lambda: obj.open(raw))
        response, ask = clock(lambda: opened.ask(q, force=True))
        d, save = clock(lambda: response.save(folder / "out"))
        tape = reading.opaque((folder / "out/question.eqg").read_bytes())
        repeat, anchor = clock(lambda: opened.ask(tape, force=True))
        pieces = Pieces.native(vocabulary().encode(q))
        if (
            opened.ask(pieces, force=True).report != repeat.report
            or repeat.report != response.report
        ):
            raise ArithmeticError("Native content streams disagree")
        optional, second = clock(lambda: opened.ask(tape))
        y = optional.save(folder / "optional")
        if d["offer"]:
            assert optional.answer == response.answer
        elif len(optional.answer) or optional.report["box"] is not None:
            raise ArithmeticError("A decline produced a glyph")
        with Image.open(folder / "out/answer.png") as pic:
            assert pic.convert("RGBA").tobytes() == repeat.answer.cells[0].rgba
        cases.append(
            dict(
                one=d,
                two=y,
                image_s=setup,
                request_s=ask,
                write_s=save,
                second_s=second,
                repeat_s=anchor,
                total_s=setup + ask + save,
            )
        )
    assert not torch.cuda.is_initialized()
    return dict(
        load_s=load_s,
        items=cases,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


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
            "equisymbol.read_accepted",
            "--page",
            str(first / "photo"),
            "--glyphs",
            str(first / "out/question.eqg"),
            "--force",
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
    assert (
        c.orjson.loads(proc.stdout.splitlines()[-1])["glyph"]
        == x["items"][0]["one"]["glyph"]
    )
    return x


def main(recount):
    from statistics import median

    t = s.begin("service")
    check, b = s.read("recount", recount)
    result, b2 = s.read("result", check["result"])
    assert check["verified"] and result["gates"] == check["gates"]
    doc, b3, records = seal.close(result["seal"])
    m, b4, _, _ = origin.close(doc["previous"])
    rows, physical, b5 = previous.closed(m["field"])
    first = timing.select(records, 16)
    assert len(first) == 32
    chosen = {j: x for j, x in enumerate(previous.native(rows, physical)) if j in first}
    scratch = Path(".local/stream-v1").resolve()
    scratch.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp) / "requests"
        folder.mkdir()
        root = Path(tmp) / "reader"
        links, total = install(root)
        with ZipFile(edition.original("test.zip")) as photos:
            for i, j in enumerate(first):
                r = rows[j]
                path = folder / str(i)
                path.mkdir()
                (path / "photo").write_bytes(photos.read(r["member"]))
                c.check(path / "photo", r["source"])
        info = folder / "questions.json"
        c.save(info, [rows[i]["question"] for i in first])
        run = command(root, folder, info, physical["weights"])
        bound = (
            b
            | b2
            | b3
            | b4
            | b5
            | links
            | s.bind(s.R / "service.py", "research/conditional_ink/service.py")
        )
        c.verify(bound)
        cases = []
        for i, (j, r) in enumerate(zip(first, run.pop("items"), strict=True)):
            page = folder / str(i)
            raw = (page / "photo").read_bytes()
            if i == 0:
                parent.verify_page(raw, page / "cold", r["one"])
            forced = parent.verify_page(raw, page / "out", r["one"])
            extra = r["two"]
            assert (
                extra["offer"] == forced["offer"]
                and extra["forecast"] == forced["forecast"]
            )
            if extra["offer"]:
                o = parent.verify_page(raw, page / "optional", extra)
                assert o["glyph"] == forced["glyph"] and o["box"] == forced["box"]
            else:
                d = page / "optional"
                assert (
                    extra == c.read(d / "reply.json") and extra["status"] == "declined"
                )
                assert extra["box"] is None and extra["glyph"] is None
                assert set(extra["files"]) == {"question.eqg"}
                assert {k.name for k in d.iterdir()} == {"question.eqg", "reply.json"}
                c.check(d / "question.eqg", extra["files"]["question.eqg"])
            assert forced["question_strip"] == chosen[j]["cue"]["question"]["sha"]
            target = records[j]["arms"]["reference"]
            clocks = {k: v for k, v in r.items() if k.endswith("_s")}
            cases.append(
                dict(
                    timing=clocks,
                    ordinal=j,
                    same_box=forced["box"] == target["box"],
                    same_pixels=forced["glyph"] == target["glyph"],
                    same_site=forced["site"] == target["site"],
                    same_offer=forced["offer"] == target["offer"],
                    probability_difference=abs(forced["forecast"] - target["forecast"]),
                )
            )
        private = {
            str(x.relative_to(folder)): c.sha(x)
            for x in folder.rglob("*")
            if x.is_file()
        }
        pin = c.save(folder / "files.json", private)
        final = s.W / "cpu_service"
        for i in range(len(first)):
            (folder / str(i) / "photo").unlink()
        import shutil

        shutil.copytree(folder, final)
        for f, digest in private.items():
            if not f.endswith("/photo"):
                c.check(final / f, digest)
        c.check(final / "files.json", pin)
    summary = {k: median([x["timing"][k] for x in cases]) for k in cases[0]["timing"]}
    counts = {
        k: sum(x[k] for x in cases)
        for k in ("same_box", "same_site", "same_pixels", "same_offer")
    }
    s.publish(
        "service",
        t,
        bound,
        recount=recount,
        n=len(first),
        installed=total,
        files=len(links),
        matched=counts,
        archive=pin,
        timings=summary,
        cold=run,
        max_drift=max(x["probability_difference"] for x in cases),
        complete_native_inputs=len(first),
        parameter_count=result["parameters"]["new"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
