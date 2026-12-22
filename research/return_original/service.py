"""Validate the comparator in a physically isolated installation on public photographs."""

from __future__ import annotations
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import subprocess
import sys
from PIL import Image
from equisymbol.visual_dialogue import reading, ink
from research.follow_ink import machine
from research.sightline import checkout
from research.answer_scene import study as previous, host, check
from . import study as s
from .study import c

LIST = Path("read-original-files.txt")
FOLDER = c.HOME / "return-original" / "service"
DEMO = s.A / "examples"


def installed(tree):
    original = host.install(tree)
    entries = set(checkout.list_files(LIST.read_text()))
    base = set(map(Path, original["files"]))
    extra = {
        LIST,
        s.path("fit"),
        s.D / "reader.safetensors",
        Path("equisymbol/read_original.py"),
        Path("equisymbol/return_release.py"),
        c.M / "return_original.py",
    }
    assert entries == base | extra and base.isdisjoint(extra)
    for src in extra:
        assert src.is_file() and not src.is_symlink()
        blob = subprocess.check_output(["git", "rev-parse", "HEAD:" + str(src)]).strip()
        assert (
            blob
            == subprocess.check_output(["git", "hash-object", "--", str(src)]).strip()
        )
        target = tree / src
        target.parent.mkdir(exist_ok=True, parents=True)
        os.link(src, target)
    return dict(
        commit=original["commit"],
        count=len(entries),
        bytes=sum(f.stat().st_size for f in entries),
        files=c.pins(entries),
    )


def compare(folder, source, previous_reply, job):
    root = folder / "output" / job["path"]
    data = c.read(root / "reply.json", job["manifest"])
    for k, pin in data["files"].items():
        c.check(root / k, pin)
    y = data["trace"]
    before = previous_reply["trace"]
    crop = reading.opaque((root / "evidence.eqg").read_bytes())
    actual = source.crop(y["box"]).convert("RGBA")
    assert len(crop) == 1 and crop.cells[0].digest == y["glyph"]
    assert (
        crop.cells[0].rgba
        == actual.tobytes()
        == Image.open(root / "evidence.png").convert("RGBA").tobytes()
    )
    assert actual.size == crop.cells[0].original().size
    assert ink.visual_hash(source) == y["source"]
    assert y["packet"] == job["answer"] == data["files"]["answer.eqg"]
    assert y["re_read"]["choice"] == y["choice"]
    assert y["moved"] == (y["box"] != y["initial"]["box"])
    same_keys = (
        "packet",
        "view",
        "grid",
        "first",
        "sites",
        "distribution",
        "answer_strip",
        "request",
        "source",
    )
    ok = all(y[k] == before[k] for k in same_keys)
    ok = ok and all(
        y["initial"][k] == before[k] for k in ("site", "choice", "box", "margin")
    )
    ok = ok and all(previous_reply[k] == data[k] for k in ("text", "stop", "complete"))
    files = {
        str(DEMO / job["path"] / key): check.copy(root / key, DEMO / job["path"] / key)
        for key in ("evidence.png", "evidence.eqg", "marked.png")
    }
    rec = dict(
        matched=ok,
        initial=y["initial"]["box"],
        returned=y["box"],
        site=y["site"],
        moved=y["moved"],
        glyph=y["glyph"],
        lookup=y["re_read"],
        answer=job["answer"],
        text=data["text"],
        stop=data["stop"],
        complete=data["complete"],
        seconds=job["seconds"],
    )
    return rec, files


def review(folder, run, tasks, pics, old):
    jobs = run["jobs"]
    assert {t["key"] for t in tasks} | {
        "pixels",
        "stream",
        "tokens",
        "again",
        "ordinary",
    } == set(jobs)
    rows = {}
    files = {}
    for item in tasks:
        key = item["key"]
        image = previous.source.picture(pics[item["image"]].read_bytes())[0]
        _, prior = check.verify(old["jobs"][key], image)
        assert jobs[key]["path"] == key
        rows[key], more = compare(folder, image, prior, jobs[key])
        files |= more
    checks = {}
    for key in ("ordinary", "pixels", "stream", "tokens", "again"):
        job = jobs[key]
        meta = c.read(folder / "output" / key / "reply.json", job["manifest"])
        assert job["path"] == key and meta["files"]["answer.eqg"] == job["answer"]
        checks[key] = old["jobs"][key]["answer"] == job["answer"]
        if key in ("pixels", "stream", "tokens"):
            checks[key] = (
                checks[key] and meta["trace"]["box"] == rows["mercer"]["returned"]
            )
    assert len(rows) == 24
    return dict(
        illustrations=rows,
        matched=sum(q["matched"] for q in rows.values()),
        moved=sum(q["moved"] for q in rows.values()),
        compatibility=checks,
        warm_median_s=median(q["seconds"] for q in rows.values()),
        files=files,
    )


def main(pin, release):
    t = s.begin("service")
    verify, b = s.read("recount", pin)
    assert verify["verified"] and not FOLDER.exists()
    compare, extra = previous.load("check", release)
    assert compare["parity"]
    replay, more = previous.load("replay", compare["replay"])
    base = previous.ledger("replay", replay["ledger"])
    plan, pics = previous.demo.acquire(previous.EXAMPLE)
    b |= (
        extra
        | more
        | s.bind(
            s.R / "service.py",
            s.R / "isolated.py",
            previous.R / "host.py",
            previous.R / "check.py",
            previous.R / "operate.py",
            "research/sightline/checkout.py",
        )
    )
    assert len(pics) > 0
    FOLDER.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with TemporaryDirectory(dir=FOLDER.parent) as tmp:
        tree = Path(tmp).resolve() / "code"
        folder = tree.parent / "instance"
        folder.mkdir()
        package = installed(tree)
        b |= package.pop("files")
        tasks = previous.stage_inputs(folder, "public", {}, plan, pics)
        assert len(tasks) == 24
        os.link(previous.R / "operate.py", tree / "operate.py")
        os.link(s.R / "isolated.py", tree / "isolated.py")
        setup = checkout.run(tree, "equisymbol.setup_sightline")
        assert setup["result"]["alphabet"] == "linked"
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for k in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
            env.pop(k, None)
        before = machine.sample(0)
        start = perf_counter()
        try:
            subprocess.run(
                [sys.executable, "-u", "isolated.py", str(folder)],
                cwd=tree,
                check=True,
                env=env,
                timeout=6400,
            )
            process_s = perf_counter() - start
            after = machine.sample(0)
            raw = c.sha(folder / "run.json")
            run = c.read(folder / "run.json", raw)
            assert run["about"]["parameters"] == sum(
                run["about"]["components"].values()
            )
            assert run["about"]["comparison_fit"] == b[str(s.path("fit"))]
            assert run["peak_reserved"] < 24 << 30
            review_results = review(folder, run, tasks, pics, base)
        except BaseException:
            folder.rename(
                FOLDER.parent / ("interrupted-" + os.environ["INVOCATION_ID"])
            )
            raise
        folder.rename(FOLDER)
    cost = {
        k: run[k]
        for k in (
            "peak_allocated",
            "peak_reserved",
            "restore_s",
            "installed_s",
            "about",
        )
    }
    c.verify(review_results["files"])
    s.publish(
        "service",
        t,
        b,
        recount=pin,
        reference=release,
        ledger=raw,
        performance=cost,
        package=package,
        process_s=process_s,
        whole_board_j=machine.consumed(before, after),
        gpu=[before, after],
        **review_results,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
