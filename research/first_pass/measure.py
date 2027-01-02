"""Time original and sequential restoration in separate, single-application processes."""

import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from research.visual_dialogue import common as c
from research.field_batches import launch

A = c.BASE / "first-pass"
W = c.HOME / "first-pass"
PLAN = "b2c2eeecf8c109e438f7cbdec7420ff6d991daf51b5d8cb21ef6dd5c0db1bff5"
DI = "c4d8b9664e5eb8e8a678b8b8ea8772fa12647e0425842f3dc3f26d9125c6d183"
BASE = "d901efe561d214247447047b427fccd158f6af027fc718057d5e86df0ffae73d"
R = Path("research/first_pass")
E = Path("equisymbol/first_pass")
LIST = launch.E / "run.json"
CODE = [
    R / "__init__.py",
    R / "worker.py",
    R / "measure.py",
    E / "__init__.py",
    E / "body.py",
    E / "studio.py",
    E / "__main__.py",
    "tests/test_first_pass.py",
    "tests/test_first_times.py",
    "research/visual_dialogue/common.py",
    "research/field_batches/launch.py",
    "equisymbol/phrase_ink/restore.py",
    "equisymbol/phrase_ink/desk.py",
    "equisymbol/phrase_ink/cli.py",
    "equisymbol/phrase_ink/runtime.py",
    "equisymbol/phrase_ink/model.py",
    "equisymbol/full_script/model.py",
    "equisymbol/full_script/alphabet.py",
    "equisymbol/full_script/desk.py",
    "equisymbol/answer_runs/desk.py",
    "equisymbol/answer_runs/tape.py",
    "tools/read_glyphs.py",
    "tools/ready_studio/runtime.py",
    "equisymbol/studio_ink/desk.py",
    "equisymbol/letter_parts/desk.py",
    "equisymbol/pictured_reading/desk.py",
    "equisymbol/glyph_studio/__init__.py",
    "equisymbol/glyph_studio/profile.py",
    "equisymbol/field_studio/__main__.py",
    "equisymbol/field_studio/workspace.py",
    "equisymbol/field_studio/batch.py",
    "equisymbol/field_studio/release.py",
]
ORDER = (("stock", "first"), ("first", "stock"), ("stock", "first"))
FIELDS = (
    "mode",
    "text",
    "accepted",
    "complete",
    "stop",
    "path",
    "status",
    "sha256",
    "components",
    "loaded",
)


def begin(stage):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 14 << 30
    assert not (A / (stage + ".json")).exists()
    W.mkdir(mode=0o700, exist_ok=True)
    assert W.stat().st_mode & 0o077 == 0 and not W.is_symlink()
    baseline = c.read(LIST, BASE)
    assert baseline["verified"] and len(baseline["result"]["items"]) == 24
    c.verify(baseline["bindings"])
    history = c.BASE / "desk-opening" / "profile.json"
    diag = c.read(history, DI)
    assert diag["previous"] == BASE and diag["verified"]
    installed = c.read(launch.T / "installed.json", baseline["installed"])
    trial = c.read(launch.T / "trial.json", installed["trial"])
    original = c.read(launch.BASE / "verify.json", launch.OLD)
    assert trial["verified"] and original["verified"] and installed["verified"]
    c.check(launch.IN, launch.ROWS)
    pins = c.pins(
        [
            *CODE,
            c.check(A / "protocol.md", PLAN),
            history,
            LIST,
            launch.IN,
            launch.T / "trial.json",
            launch.T / "installed.json",
            launch.BASE / "verify.json",
        ]
    )
    return t, pins, baseline["result"]["items"], trial, original


def submit(stage, index, mode, expected, trial, original):
    is_cold = stage == "cold"
    stem = stage + "-" + str(index) + "-" + mode
    done = W / (stem + ".json")
    if done.exists():
        raise FileExistsError(stem)
    with TemporaryDirectory(prefix="open-reader-") as temp:
        here = Path(temp)
        tasks, _, examples, setup = launch.jobs(here, original, trial)
        c.verify(examples)
        assert len(tasks) == 24
        if is_cold:
            (here / "one.jsonl").write_bytes(setup.read_bytes().splitlines()[6] + b"\n")
            expected = expected[6:7]
            tasks = tasks[6:7]
        command = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "research.first_pass.worker",
            mode,
            stage,
            temp,
        ]
        tick = perf_counter()
        proc = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=550
        )
        finish = perf_counter()
        if proc.returncode:
            logfile = W / (stem + ".log")
            c.install(logfile, lambda f: f.write(proc.stdout + b"\n" + proc.stderr))
            raise RuntimeError(f"{stem} exited {proc.returncode}, see {logfile}")
        doc = c.read(here / "observed.json")
        mark = [
            float(line.split()[1])
            for line in proc.stdout.splitlines()
            if line.startswith(b"SAVED ")
        ]
        assert len(mark) == int(is_cold)
        if mark:
            assert tick < mark[0] < finish
        assert mode == doc["mode"] and doc["task"] == stage
        reading = launch.read_results(here / "answers", tasks, doc["rows"])
        assert reading["loads"] == [1]
        assert reading["packets"] == (4 if is_cold else 62)
        same = [
            all(x[k] == y[k] for k in FIELDS)
            for x, y in zip(reading["items"], expected, strict=True)
        ]
        item = doc["rows"][0]
        measurements = dict(
            index=index,
            mode=mode,
            stage=stage,
            saved_s=mark[0] - tick if mark else None,
            process_s=finish - tick,
            cpu_s=doc["cpu"],
            rss_kib=doc["rss_kib"],
            allocated=doc["peak"],
            setup_s=item["loading_seconds"] if is_cold else doc["opened_s"],
            question_s=item["seconds"] - item["loading_seconds"] if is_cold else None,
            rows=len(same),
            equal=sum(same),
            matches=same,
            packets=reading["packets"],
            files=c.digest(
                json.dumps([r["components"] for r in reading["items"]], sort_keys=True)
            ),
        )
        record = dict(
            observations=measurements,
            items=reading["items"],
            state=doc["state"],
            request=c.sha(setup),
            output=c.digest(proc.stdout),
            errors=c.digest(proc.stderr),
        )
        measurements["receipt"] = c.save(done, record)
        print(
            stem,
            sum(same),
            len(same),
            round(measurements["saved_s"] or measurements["process_s"], 3),
            flush=True,
        )
        return measurements, doc["state"]


def save(stage, clock, b, **data):
    c.verify(b)
    pressure = c.cost(clock)
    size = sum(x.stat().st_size for x in W.rglob("*") if x.is_file())
    assert (
        pressure["memory.swap.peak"] == "0"
        and pressure["wall_s"] < 3600
        and size < 1 << 30
        and shutil.disk_usage(".").free > 48 << 30
    )
    print(
        stage,
        c.save(
            A / (stage + ".json"),
            dict(
                stage=stage,
                verified=True,
                cost=pressure,
                bindings=b,
                storage=size,
                **data,
            ),
        ),
        flush=True,
    )


def compare(rows):
    assert [row["mode"] for row in rows] == [a for p in ORDER for a in p]
    times = {}
    for key in ORDER[0]:
        selected = [r for r in rows if r["mode"] == key]
        times[key] = {
            name: statistics.median(r[name] for r in selected)
            for name in (
                "saved_s",
                "setup_s",
                "process_s",
                "cpu_s",
                "rss_kib",
                "allocated",
                "question_s",
            )
        }
    ratio = times["first"]["saved_s"] / times["stock"]["saved_s"]
    pairs = []
    for k in range(0, 6, 2):
        one = {v["mode"]: v["saved_s"] for v in rows[k : k + 2]}
        pairs.append(one["first"] / one["stock"])
    criteria = dict(
        replies=all(v["equal"] == v["rows"] == 1 for v in rows),
        median=ratio <= 0.85,
        paired=max(pairs) < 1.0,
    )
    return dict(median=times, ratio=ratio, paired=pairs, criteria=criteria)


def main(pin):
    assert pin == DI
    t, b, prior, trial, original = begin("cold")
    measurements = []
    for i, mode in enumerate([v for k in ORDER for v in k]):
        info, state = submit("cold", i, mode, prior, trial, original)
        assert state is None
        measurements.append(info)
    totals = compare(measurements)
    save("cold", t, b, profile=pin, reference=BASE, runs=measurements, **totals)


if __name__ == "__main__":
    main(*sys.argv[1:])
