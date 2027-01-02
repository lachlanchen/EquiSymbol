"""Run only the installed command. Archive failures and all real packets."""

import sys
import shutil
import subprocess
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
from research.field_batches import launch
from tools import field_edition as install
from . import study as s
from .study import c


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
    assert child.returncode in (0, 2, 3)
    rows = [json.loads(x) for x in (root / "outputs").read_bytes().splitlines()]
    return dict(
        exit=child.returncode,
        seconds=used,
        requests=c.sha(root / "jobs.jsonl"),
        stdout=c.sha(root / "outputs"),
        log=c.sha(root / "errors"),
    ), rows


def retain(root, jobs, rows):
    assert len(jobs) == len(rows)
    archive = []
    seen = {}

    def collect(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED) as z:
            for i, (job, row) in enumerate(zip(jobs, rows, strict=True), 1):
                assert row["line"] == i
                rec = dict(output=row, streams={})
                archive.append(rec)
                if "error" in row:
                    assert row["complete"] is False
                    continue
                assert row["folder"] == f"{i:04d}" and row["mode"] == job["mode"]
                path = root / "full" / row["folder"]
                log = c.read(path / "trace.json")
                assert log["status"] == row["status"] and log["path"] == row["path"]
                rec["trace"] = log
                for key in ("input", "question", "answer", "citation"):
                    loc = path / key
                    if not loc.is_dir():
                        continue
                    pair = launch.check_record(loc)
                    rec["streams"][key] = pair
                    seen[pair] = seen.get(pair, 0) + 1
                    if seen[pair] == 1:
                        z.write(loc / "reading.eqr", pair + ".eqr")
                assert all(k in rec["streams"] for k in ("input", "question"))
                if "stream" in row:
                    assert row["stream"] == row["folder"] + "/answer/reading.eqr"
                    assert rec["streams"]["answer"] == row["sha256"]
                    assert (
                        c.read(path / "answer" / "record.json")["text"] == row["text"]
                    )
                else:
                    assert not row["complete"] and row["text"] == ""
            for name in ("outputs", "jobs.jsonl", "errors"):
                z.write(root / name, name)

    store = c.install(s.W / s.STREAMS, collect)
    files = {s.STREAMS: store, s.RECORDS: c.rows(s.W / s.RECORDS, archive)}
    with ZipFile(c.check(s.W / s.STREAMS, store)) as z:
        assert z.testzip() is None and len(z.namelist()) == len(seen) + 3
    assert len(list(c.consume(s.W / s.RECORDS, files[s.RECORDS]))) == len(archive)
    return files, len(seen), sum(seen.values())


def main(pin):
    t, b, manifest = s.begin("emit", "panel", pin)
    live = c.read(s.INSTALLED, s.ACTIVE)
    assert live["verified"]
    options, menus = install.candidates(s.ACTIVE, False)
    prefix = Path.home() / ".local"
    exe = prefix / "bin" / install.CMD
    desktop = prefix / "share/applications" / install.DESKTOP
    assert (
        exe.readlink() == options[1]
        and c.sha(exe) == live["command"]
        and desktop.read_bytes() == menus[1]
    )
    root = Path(mkdtemp(prefix="number-requests-", dir="/tmp"))
    with (s.W / "outside").open("x") as trace:
        trace.write(str(root))
    for f, h in manifest["files"].items():
        if f == s.PANEL:
            continue
        shutil.copyfile(c.check(s.W / f, h), root / f)
        c.check(root / f, h)
    jobs = [json.loads(x) for x in (root / s.TASKS).read_bytes().splitlines()]
    assert len(jobs) == manifest["jobs"]
    process, rows = execute(exe, root)
    print("done", len(rows), process["seconds"], flush=True)
    assert process["requests"] == manifest["files"][s.TASKS]
    files, distinct, packets = retain(root, jobs, rows)
    assert c.sha(exe) == live["command"] and desktop.read_bytes() == menus[1]
    s.close(
        "emit",
        t,
        b,
        files,
        installed=s.ACTIVE,
        panel=pin,
        process=process,
        command=live["command"],
        distinct=distinct,
        packets=packets,
        count=len(rows),
        errors=sum("error" in r for r in rows),
    )
    shutil.rmtree(root)


if __name__ == "__main__":
    main(*sys.argv[1:])
