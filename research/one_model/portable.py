"""Confirm the offline directory against a fresh restore of the admitted system."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.glyph_law.inputs import bounds
from research.stream_legend import sha, read, write
from . import directory
from .select import PUBLIC, PRIVATE

PLAN = "5d5b47f7a9fa28981e44b9699da060fa5fffa0a42477040facc7d114cce8c14b"
REPLICA = Path("research/one_model/replica.py")
TRIALS = ("page", "picture", "en-cover", "zh-write")


def inputs(stage, pin):
    if stage not in {"reading", "writing"}:
        raise ValueError(stage)
    release = PUBLIC / (stage + ".json")
    if sha(PUBLIC / "portable.md") != PLAN or sha(release) != pin:
        raise ValueError("Incorrect release")
    record = read(release)
    if record["stage"] != stage or not record["checks"]["passed"]:
        raise ValueError("The assembled model must pass its comparison")
    if record["checks"]["enrolled"] != record["checks"]["equal"]:
        raise ValueError("Unequal component records")
    model = PRIVATE / stage / "model"
    assert record["files"] == {
        p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in model.iterdir()
    }
    assert record["digest"] == sha(model / "model.json")
    assert all(sha(k) == v for k, v in record["code"].items())
    assert all(sha(PUBLIC.parent / k) == v for k, v in record["pins"].items())
    code = {
        name: sha(name)
        for name in (
            "equisymbol/single.py",
            str(REPLICA),
            "research/one_model/directory.py",
            "research/one_model/portable.py",
        )
    }
    return model.resolve(), dict(plan=PLAN, release=pin, stage=stage, model=record["digest"], code=code)


def execute(args, work, *, body=None):
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONHOME", "PYTHONPATH"}}
    t = perf_counter()
    proc = subprocess.run(
        [sys.executable, "-B", *args], input=body, capture_output=True, cwd=work, env=env, timeout=320
    )
    seconds = perf_counter() - t
    if proc.returncode:
        print(proc.stderr.decode(errors="replace")[-2000:], file=sys.stderr, flush=True)
        raise RuntimeError("Offline replay failed")
    return json.loads(proc.stdout), seconds


def verify(work, model, pin):
    root = work / "ilm"
    index = directory.build(root, model, pin, link=True)
    files = directory.check(root, index)
    expected = REPLICA.read_bytes()
    records = {}
    for mode in ("checkout", "application"):
        r, duration = execute(["-I", "-", mode, str(model), pin, str(Path.cwd())], work, body=expected)
        if missing := set(r["resources"]).difference(files["files"]):
            raise ValueError(f"Resources absent from release {sorted(missing)}")
        records[mode] = dict(**r, process_seconds=duration)
    a, b = records.values()
    for key in ("checks", "inputs", "inventory", "images", "imports", "versions", "resources"):
        if a[key] != b[key]:
            raise ValueError("Changed " + key)
    assert b["inputs"].keys() == {"en", "zh"} and len(b["checks"]) >= 19
    assert all(path in files["files"] for path in b["imports"].values())
    commands = {}
    for key in TRIALS:
        command = b["commands"][key][:]
        assert command[-2] == "--output"
        command[-1] = "cli-" + key
        reply, seconds = execute(["./ilm", *command], work)
        folder = work / command[-1]
        assert b["checks"][key] == sha(folder / "result.json")
        assert reply == read(folder / "result.json")
        for name, digest in reply["files"].items():
            assert sha(folder / name) == digest
        commands[key] = dict(seconds=seconds, verified=True, receipt=b["checks"][key])
    assert files == directory.check(root, index)
    selected = {}
    for key, data in b["images"].items():
        if "answer" in data:
            selected[key] = dict(
                status=data["status"],
                cells=data["answer"]["cells"],
                stop=data["stop"],
                fingerprint=data["answer"]["sha256"],
            )
    summary = {
        k: {f: v[f] for f in ("timings", "rss_kib", "load", "wall", "process_seconds")}
        for k, v in records.items()
    }
    return dict(
        verification=index,
        resources=b["resources"],
        bytes=files["bytes"],
        manifest_bytes=(root / "system.json").stat().st_size,
        files=len(files["files"]),
        modules=len(b["imports"]),
        inventory=b["inventory"],
        versions=b["versions"],
        matches=b["checks"],
        inputs=b["inputs"],
        answers=selected,
        processes=summary,
        cli=commands,
    )


def main(stage, pin):
    started = perf_counter()
    core = bounds(8, False)
    model, b = inputs(stage, pin)
    destination = PRIVATE / stage / "application"
    out = PUBLIC / ("portable-" + stage + ".json")
    if out.exists() or destination.exists():
        raise FileExistsError("Preserve existing results")
    with TemporaryDirectory(dir=directory.BASE.parent, prefix=".glyph-check-") as tmp:
        work = Path(tmp).resolve()
        assert not work.is_relative_to(directory.BASE)
        result = verify(work, model, b["model"])
        assert (model, b) == inputs(stage, pin)
        seconds = perf_counter() - started
        memory = int((core / "memory.peak").read_text())
        swap = int((core / "memory.swap.peak").read_text())
        assert seconds < 1200 and not swap
        (work / "ilm").rename(destination)
        assert directory.check(destination, result["verification"])["model"] == b["model"]
        examples = PRIVATE / stage / "offline-checks"
        if examples.exists():
            raise FileExistsError(examples)
        shutil.move(work / "application", examples)
        write(out, dict(bindings=b, **result, cost=dict(seconds=seconds, peak=memory, swap=swap)))
        print("offline", len(result["matches"]), result["files"], sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
