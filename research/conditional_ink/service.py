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
from .study import c
from research.bilingual_evidence import source, write, edition

LIST = Path("conditional-files.txt")
RUNTIME = Path("equisymbol/read_conditional_ink.py")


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


def select(items):
    observed = set()
    for i, item in enumerate(items):
        if item["rgb"] not in observed:
            observed.add(item["rgb"])
            yield i
            if len(observed) == 16:
                return
    raise ValueError("Need sixteen actual pages")


def issue(batch, path, reader):
    import cv2
    from PIL import Image
    import torch
    from equisymbol import read_conditional_ink as cmd
    from equisymbol.visual_dialogue import reading
    from radial.ilm.tokens import vocabulary, Pieces

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert "research" not in sys.modules and not torch.cuda.is_initialized()
    assert (
        Path(cmd.__file__).resolve()
        == Path("equisymbol/read_conditional_ink.py").resolve()
    )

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
        response, ask = clock(lambda: opened.ask(q))
        d, save = clock(lambda: response.save(folder / "out"))
        tape = reading.opaque((folder / "out/question.eqg").read_bytes())
        repeat, anchor = clock(lambda: opened.ask(tape))
        pieces = Pieces.native(vocabulary().encode(q))
        if (
            opened.ask(pieces).report != repeat.report
            or repeat.report != response.report
        ):
            raise ArithmeticError("Native content streams disagree")
        alternative = reading.opaque((folder / "answer.eqg").read_bytes())
        with_ink, second = clock(lambda: opened.ask(tape, answer=alternative))
        y = with_ink.save(folder / "combined")
        assert (
            with_ink.report["choices"]["question"]
            == response.report["choices"]["question"]
        )
        with Image.open(folder / "out/answer.png") as pic:
            assert pic.convert("RGBA").tobytes() == repeat.glyph.rgba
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


def verify_page(raw, folder, record):
    from PIL import Image
    from equisymbol.visual_dialogue import reading
    from .seal import reference
    import numpy as np

    info = c.read(folder / "reply.json")
    if record is not None:
        assert info == record
    for name, pin in info["files"].items():
        c.check(folder / name, pin)
    photo, _ = source.picture(raw)
    reference.verify_crop(np.asarray(photo), info, {})
    strip = reading.opaque((folder / "answer.eqg").read_bytes())
    assert len(strip.cells) == 1 and strip.cells[0].digest == info["glyph"]
    with Image.open(folder / "answer.png") as pic:
        assert pic.convert("RGBA").tobytes() == strip.cells[0].rgba
    return info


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
            "equisymbol.read_conditional_ink",
            "--page",
            str(first / "photo"),
            "--glyphs",
            str(first / "out/question.eqg"),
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
    earlier, b = s.read("recount", recount)
    details, b2 = s.read("result", earlier["result"])
    assert earlier["study"] == details["which"] == "field"
    rows, physical, b3 = seal.closed(details["field"])
    w, tc, _ = write.release(physical["writer"])
    assert rows == w
    packets = write.packets(w, tc)
    first = list(select(w))
    chosen = {i: v for i, v in enumerate(seal.native(w, physical)) if i in first}
    assert len(chosen) == 16
    area = Path(".local/stream-v1").resolve()
    area.mkdir(exist_ok=True, parents=True)
    pins = c.pins([s.R / "service.py"])
    with TemporaryDirectory(dir=area) as tmp:
        path = Path(tmp) / "inputs"
        root = Path(tmp) / "reader"
        links, total = install(root)
        path.mkdir()
        with ZipFile(edition.original("test.zip")) as photos:
            for i, j in enumerate(first):
                data = path / str(i)
                data.mkdir()
                r = rows[j]
                (data / "photo").write_bytes(photos.read(r["member"]))
                c.check(data / "photo", r["source"])
                (data / "answer.eqg").write_bytes(packets[j])
                c.check(data / "answer.eqg", chosen[j]["answer"])
        info = path / "requests"
        c.save(info, [rows[i]["question"] for i in first])
        bench = command(root, path, info, physical["weights"])
        bound = b | b2 | b3 | pins | links
        c.verify(bound)
        app = bench.pop("items")
        checks = []
        for i, (j, x) in enumerate(zip(first, app, strict=True)):
            folder = path / str(i)
            raw = (folder / "photo").read_bytes()
            expected = chosen[j]
            assert expected["ordinal"] == j
            if i == 0:
                verify_page(raw, folder / "cold", x["one"])
            times = {k: v for k, v in x.items() if k.endswith("_s")}
            shot = {"ordinal": i, "original": j, "timing": times}
            for key, name, role in (
                ("one", "out", "question"),
                ("two", "combined", "corrected"),
            ):
                item = verify_page(raw, folder / name, x[key])
                assert item["question_strip"] == expected["cue"]["question"]["sha"]
                if key == "two":
                    assert item["answer_strip"] == expected["cue"]["answer"]["sha"]
                    assert (
                        item["answer_visible"] == expected["cue"]["answer"]["present"]
                    )
                target = expected["arms"][role]
                choice = item["choices"][role]["choice"] == target["choice"]
                shot[role] = dict(
                    same_site=choice,
                    same_box=item["box"] == target["box"],
                    same_pixels=item["glyph"] == target["glyph"],
                )
            checks.append(shot)
        final = s.W / "cpu_service"
        if final.exists():
            raise FileExistsError("Stored service outputs exist")
        private = {
            str(x.relative_to(path)): c.sha(x) for x in path.rglob("*") if x.is_file()
        }
        pin = c.save(path / "files.json", private)
        # Retain the small response set. The photos already have an archive.
        for i in range(len(first)):
            (path / str(i) / "photo").unlink()
        import shutil

        shutil.copytree(path, final)
        for k, h in private.items():
            if not k.endswith("/photo"):
                c.check(final / k, h)
        c.check(final / "files.json", pin)
    routes = {
        k: {name: sum(r[k][name] for r in checks) for name in checks[0][k]}
        for k in ("question", "corrected")
    }
    summary = {k: median([x["timing"][k] for x in checks]) for k in checks[0]["timing"]}
    s.publish(
        "service",
        t,
        bound,
        recount=recount,
        terminal=physical["weights"],
        n=len(first),
        installed=total,
        files=len(links),
        routes=routes,
        archive=pin,
        timings=summary,
        cold=bench,
        complete_native_inputs=len(first),
        verified_pixels=len(first) * 2 + 1,
        available_for_quality_transfer_only_if_identical=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
