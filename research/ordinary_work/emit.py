"""One process, no benchmark field enters the local workstation application."""

import os
from pathlib import Path
import sys
import json
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import mkdtemp
import subprocess
import shutil
from time import perf_counter
from research.visual_dialogue import common as c
from research.calculation_paths import study as s, panel
from research.field_batches import launch
from tools import field_edition as install

PLAN = "e80633fab2d9f4d07d5bb04de19866f3c4745cf57e0159500c769554b64c1437"
A = c.BASE / "ordinary-work"
W = c.HOME / "ordinary-work"
R = Path("research/ordinary_work")
LOG = "answers.gz"
BLOB = "streams.zip"
SIZE = 250


def begin(stage):
    os.umask(0o077)
    W.mkdir(exist_ok=True, mode=0o700)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    assert not (A / (stage + ".json")).exists()
    assert len(os.sched_getaffinity(0)) == 1
    return c.start(), c.pins(
        [
            R / "emit.py",
            R / "__init__.py",
            R / "score.py",
            "tests/test_ordinary_work.py",
            c.check(A / "protocol.md", PLAN),
            "research/visual_dialogue/common.py",
            "research/calculation_paths/study.py",
            "research/calculation_paths/panel.py",
            "equisymbol/field_studio/batch.py",
            "equisymbol/field_studio/answers.py",
            "equisymbol/phrase_ink/cli.py",
            "research/field_batches/launch.py",
            "tools/field_edition.py",
            "tools/ilm-field-studio",
        ]
    )


def close(t, b, name, **fields):
    c.verify(b)
    used = c.cost(t)
    assert used["wall_s"] < (3600 if name == "emit" else 1200)
    assert used["memory.swap.peak"] == "0" and int(used["memory.max"]) <= 5 << 30
    size = sum(q.stat().st_size for q in W.rglob("*") if q.is_file())
    assert size <= 2 << 30 and shutil.disk_usage(".").free > 48 << 30
    print(
        name,
        c.save(
            A / (name + ".json"),
            dict(
                stage=name,
                verified=True,
                bindings=b,
                controller=used,
                storage=size,
                **fields,
            ),
        ),
        flush=True,
    )


def order(visible, n=SIZE):
    ranked = sorted(
        (sha256(("one-by-one/" + q["picture"]).encode("ascii")).digest(), i)
        for i, q in enumerate(visible)
        if q["corpus"] == "main"
    )
    if len(ranked) < n:
        raise ValueError("Too few inputs")
    return [i for _, i in ranked[:n]]


def intake(root, manifest):
    doc = s.read("panel", manifest)
    names = list(s.rows(doc, panel.QUESTIONS))
    assert sum(x["corpus"] == "main" for x in names) == 1319
    slots = order(names)
    assert len(set(names[i]["picture"] for i in slots)) == SIZE
    tasks = []
    with ZipFile(s.file(doc, panel.PIXELS)) as z:
        for k, i in enumerate(slots):
            address = names[i]["picture"]
            path = root / (str(k) + ".png")
            path.write_bytes(panel.contents(z, address, "png"))
            assert c.sha(path) == address
            for mode in ("work", "paths") if k % 2 == 0 else ("paths", "work"):
                tasks.append(dict(mode=mode, page=dict(file=path.name)))
    (root / "jobs.jsonl").write_bytes(
        b"".join(json.dumps(t).encode() + b"\n" for t in tasks)
    )
    return slots, tasks


def execute(exe, root):
    # Use only the installed interface, with its own hardware lock and memory cap.
    t = perf_counter()
    with (root / "outputs").open("xb") as out, (root / "errors").open("xb") as logs:
        with subprocess.Popen(
            [exe, "--batch", "jobs.jsonl", "--out", "full"],
            cwd=root,
            stdout=out,
            stderr=logs,
            stdin=subprocess.DEVNULL,
        ) as child:
            while child.poll() is None:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    elapsed = perf_counter() - t
                    print(
                        "job",
                        len((root / "outputs").read_bytes().splitlines()),
                        round(elapsed, 1),
                        flush=True,
                    )
                    if elapsed >= 3390:
                        child.terminate()
                        raise TimeoutError("Job time budget")
    used = perf_counter() - t
    assert child.returncode in (0, 3)
    rows = [json.loads(x) for x in (root / "outputs").read_bytes().splitlines()]
    return dict(
        exit=child.returncode,
        seconds=used,
        requests=c.sha(root / "jobs.jsonl"),
        stdout=c.sha(root / "outputs"),
        log=c.sha(root / "errors"),
    ), rows


def finish(root, slots, tasks, rows):
    result = launch.read_results(root / "full", tasks, rows)
    assert len(rows) == 2 * SIZE and result["loads"] == [1] and not result["reused"]
    archive = []
    seen = set()

    def stream(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for j, record in enumerate(result["items"]):
                assert record["loaded"] and record["path"] == "writer"
                folder = root / "full" / record["folder"]
                log = c.read(folder / "trace.json", record["trace"])
                assert log["operation"] == tasks[j]["mode"] == record["mode"]
                if record["mode"] == "paths":
                    paths = log["extra"]
                    assert (
                        paths["ordinal"] == 0
                        and paths["seed"] == 30270601
                        and len(paths["paths"]) == 9
                    )
                    win = paths["paths"][paths["index"]]
                    assert (
                        win["text"] == record["text"]
                        and win["stop"] == record["stop"]
                        and win["packet"] == record.get("sha256")
                    )
                else:
                    paths = None
                for kind, key in record["components"].items():
                    body = (folder / kind / "reading.eqr").read_bytes()
                    assert c.digest(body) == key
                    if key not in seen:
                        seen.add(key)
                        z.writestr(key + ".eqr", body)
                archive.append(
                    dict(
                        index=slots[j // 2],
                        request=j,
                        picture=c.sha(root / tasks[j]["page"]["file"]),
                        row=record,
                        extra=paths,
                        report=log,
                    )
                )
            for name in ("outputs", "jobs.jsonl", "errors"):
                z.write(root / name, name)

    binary = c.install(W / BLOB, stream)
    files = {BLOB: binary, LOG: c.rows(W / LOG, archive)}
    assert len(list(c.consume(W / LOG, files[LOG]))) == SIZE * 2
    with ZipFile(c.check(W / BLOB, files[BLOB])) as z:
        assert z.testzip() is None and len(z.namelist()) == len(seen) + 3
    return files, len(seen), result["packets"]


def main(activation, source):
    t, b = begin("emit")
    latest = launch.T / "installed.json"
    live = c.read(latest, activation)
    assert live["verified"] and live["enabled"]["paths"]
    options, menus = install.candidates(activation, False)
    prefix = Path.home() / ".local"
    exe = prefix / "bin" / install.CMD
    desktop = prefix / "share/applications" / install.DESKTOP
    assert (
        exe.readlink() == options[1]
        and c.sha(exe) == live["command"]
        and desktop.read_bytes() == menus[1]
    )
    b.update(c.pins([latest, c.check(s.path("panel"), source)]))
    temp = Path(mkdtemp(prefix="studio-jobs-", dir="/tmp"))
    assert not temp.resolve().is_relative_to(Path.cwd())
    with (W / "outside").open("x") as tracker:
        tracker.write(str(temp))
    slots, tasks = intake(temp, source)
    process, rows = execute(exe, temp)
    assert all("error" not in r for r in rows)
    print("process", process["exit"], process["seconds"], len(rows), flush=True)
    files, distinct, streams = finish(temp, slots, tasks, rows)
    assert c.sha(exe) == live["command"] and desktop.read_bytes() == menus[1]
    close(
        t,
        b,
        "emit",
        installed=activation,
        panel=source,
        process=process,
        files=files,
        tasks=len(tasks),
        count=len(slots),
        packets=streams,
        members=distinct,
        command=live["command"],
        selection=c.digest(json.dumps(slots).encode()),
    )
    # Original inputs are held already. Keep the raw outputs and paired files
    # above and release only the duplicate unpacked tree made for this command.
    shutil.rmtree(temp)


if __name__ == "__main__":
    main(*sys.argv[1:])
