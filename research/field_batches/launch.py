"""Offer a fixed job list to the user's actual executable outside the checkout."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import os
import sys
import subprocess

from equisymbol.paired_stream import PairedStrip, parts
from research.visual_dialogue import common as c
from tools import field_edition as install

IN = c.BASE / "studio-batch.jsonl"
E = c.BASE / "field-batches"
T = c.BASE / "field-studio"
BASE = c.BASE / "single-writer"
RULE = "2bf5436ae714143f2c9ddf00f288760723b89524606235dc27e44c60e35034f2"
ROWS = "1ca40456cae3a28212307e1798cc15d77353d0e32f93b7fecb24d3eaf2229852"
OLD = "ae29266b256cd27bb85ab2c379c84f6c463cfc56c45d5dc0e874459c5b0b14ee"


def check_record(path):
    raw = (path / "reading.eqr").read_bytes()
    original, proposed = parts(raw)
    assert original == (path / "original.eqg").read_bytes()
    assert proposed == (path / "reading.eqg").read_bytes()
    strip = PairedStrip.loads(raw)
    record = c.read(path / "record.json")
    assert len(strip) == record["count"] and record["eqr_sha256"] == c.digest(raw)
    return c.digest(raw)


def read_results(directory, items, report):
    archive = {}
    order = []
    links = 0
    loads = []
    products = 0
    assert len(items) == len(report)
    for i, (job, row) in enumerate(zip(items, report, strict=True), 1):
        assert (
            row["line"] == i
            and row["folder"] == f"{i:04d}"
            and row["mode"] == job["mode"]
        )
        entry = directory / row["folder"]
        trace = c.read(entry / "trace.json")
        assert trace["status"] == row["status"] and trace["path"] == row["path"]
        assert trace["writer_loaded"] == row["loaded"]
        if row["loading_seconds"] > 0:
            loads.append(i)
        checks = {}
        for component in ("input", "question", "answer", "citation"):
            if not (entry / component).is_dir():
                continue
            checks[component] = check_record(entry / component)
            products += 1
        assert "input" in checks and ("question" in checks) == ("question" in job)
        for slot, component in [("page", "input"), ("question", "question")]:
            spec = job.get(slot)
            if isinstance(spec, dict) and "reply" in spec:
                assert archive[spec["reply"]] == checks[component]
                links += 1
        if "stream" in row:
            location = directory / row["stream"]
            assert location.parent.parent == entry
            assert checks[location.parent.name] == c.sha(location) == row["sha256"]
            assert c.read(location.parent / "record.json")["text"] == row["text"]
            if row["complete"]:
                archive[i] = row["sha256"]
        else:
            assert not row["complete"] and row["text"] == ""
        order.append(dict(**row, components=checks, trace=c.sha(entry / "trace.json")))
    return dict(items=order, reused=links, packets=products, loads=loads)


def jobs(path, original, trial):
    # Only public examples. Copy the small fixtures so that the relative paths
    # remain valid when the command runs outside the working tree.
    request = [json.loads(raw) for raw in IN.read_text().splitlines()]
    fixed = len(request)
    assert fixed == 17
    bound = {}
    for row in request:
        for val in row.values():
            if not isinstance(val, dict) or "file" not in val:
                continue
            key = Path(val["file"])
            assert key.parent == Path("single-writer/examples")
            src = c.check(c.BASE / key, original["assets"][key.name])
            dst = path / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            bound[str(src)] = c.sha(dst)
    more = {}
    for name, item in sorted(trial["samples"].items()):
        mode = item["operation"]
        if mode in ("recall", "paths", "translate"):
            request.append(dict(mode=mode, page=item["text"]))
            more[name] = len(request)
    request.append(request[8])
    setup = path / "list.jsonl"
    setup.write_bytes(
        IN.read_bytes()
        + b"".join(
            json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in request[fixed:]
        )
    )
    assert [json.loads(x) for x in setup.read_bytes().splitlines()] == request
    return request, more, bound, setup


def execute(exe, directory, args, stdin, expected):
    start = perf_counter()
    result = subprocess.run(
        [exe, *args], cwd=directory, input=stdin, capture_output=True, timeout=830
    )
    elapsed = perf_counter() - start
    if result.returncode not in expected:
        print(
            "exit",
            result.returncode,
            result.stderr.decode(errors="replace")[-400:],
            flush=True,
        )
        print(result.stdout.decode(errors="replace")[-320:], flush=True)
        raise ValueError("Batch process failed")
    reply = [json.loads(x) for x in result.stdout.splitlines()]
    return dict(
        wall_s=elapsed, stdout=c.digest(result.stdout), exit=result.returncode
    ), reply


def compare(src, more, record):
    trials = src["samples"]
    judged = record["items"]
    expected = {}
    for name, i in {
        **more,
        "notice0": 9,
        "notice1": 15,
        "work-en": 13,
        "work-zh": 14,
    }.items():
        prev = trials[name]
        row = judged[i - 1]
        expected[name] = dict(
            answer=prev["answer"] == row.get("sha256"),
            stop=prev["stop"] == row["stop"],
            status=prev["status"] == row["status"],
            response=prev["response"] == row["text"],
            source=prev["source"] == row["components"]["input"],
        )
    same = {}
    for a, b in [(5, 7), (8, 9), (9, 10), (1, 17), (9, len(judged))]:
        lhs, rhs = judged[a - 1], judged[b - 1]
        same[f"{a}-{b}"] = dict(
            answer=lhs.get("sha256") == rhs.get("sha256"),
            text=lhs["text"] == rhs["text"],
            stop=lhs["stop"] == rhs["stop"],
            source=lhs["components"]["input"] == rhs["components"]["input"],
            question=lhs["components"]["question"] == rhs["components"]["question"],
        )
    return dict(trial=expected, pairs=same)


def run(pin):
    os.umask(0o077)
    clock = c.start()
    dest = E / "run.json"
    assert not dest.exists()
    trial_path = T / "trial.json"
    installed = c.read(T / "installed.json", pin)
    trial = c.read(trial_path, installed["trial"])
    original = c.read(BASE / "verify.json", OLD)
    assert trial["verified"] and original["verified"] and installed["verified"]
    choices, menus = install.candidates(pin, False)
    folder = Path.home() / ".local"
    exe = folder / "bin" / install.CMD
    menu = folder / "share/applications" / install.DESKTOP
    assert (
        exe.is_symlink()
        and exe.readlink() == choices[1]
        and menu.read_bytes() == menus[1]
    )
    desktop = c.sha(menu)
    assert c.sha(exe) == installed["command"]
    bound = c.pins(
        [
            c.check(E / "protocol.md", RULE),
            c.check(IN, ROWS),
            T / "installed.json",
            trial_path,
            BASE / "verify.json",
            "equisymbol/field_studio/batch.py",
            "tests/test_field_batch.py",
            "tools/field_edition.py",
            "research/field_batches/launch.py",
        ]
    )
    with TemporaryDirectory() as tmp:
        here = Path(tmp)
        assert not here.resolve().is_relative_to(Path.cwd())
        outside = here / "calling"
        outside.mkdir()
        request, more, examples, setup = jobs(here, original, trial)
        bound.update(examples)
        assert c.read(trial_path) == trial
        first = (
            b"\n".join(
                IN.read_bytes().splitlines()[:2]
                + [b"broken", b'{"mode":"read","page":{"reply":1}}']
            )
            + b"\n"
        )
        pipe, lines = execute(
            exe, outside, ["--batch", "-", "--out", "stream"], first, [2]
        )
        assert [r["line"] for r in lines] == [1, 2, 3, 4] and "error" in lines[2]
        for i in (0, 1, 3):
            row = lines[i]
            assert row["complete"] and not row["loaded"]
            local = outside / "stream" / row["stream"]
            assert check_record(local.parent) == row["sha256"] == lines[0]["sha256"]
        pipe.update(rows=lines, stdin=c.digest(first))
        print("pipe", len(lines), pipe["wall_s"], flush=True)
        result, rows = execute(
            exe, outside, ["--batch", "../list.jsonl", "--out", "all"], None, [0, 3]
        )
        result.update(read_results(outside / "all", request, rows))
        assert result["reused"] == 6
        result.update(
            manifest=c.sha(setup), checked=compare(trial, more, result), addition=more
        )
        size = sum(f.stat().st_size for f in here.rglob("*") if f.is_file())
        assert size < 256 << 20
        result.update(size=size)
    c.verify(bound)
    assert c.sha(menu) == desktop and c.sha(exe) == installed["command"]
    # Cold CPU ink reader first, one transition to the GPU on the first question.
    result["single_load"] = result["loads"] == [1, 5] and all(
        row["loaded"] == (row["line"] >= 5) for row in rows
    )
    result["identical"] = all(
        ok
        for group in result["checked"].values()
        for item in group.values()
        for ok in item.values()
    )
    result["all_complete"] = all(r["complete"] for r in rows)
    result["ready"] = all(
        result[k] for k in ("single_load", "identical", "all_complete")
    )
    cost = c.cost(clock)
    assert cost["wall_s"] < 1800 and cost["memory.swap.peak"] == "0"
    note = dict(
        verified=True,
        stage="run",
        bindings=bound,
        installed=pin,
        desktop=desktop,
        command=installed["command"],
        controller=cost,
        stdin=pipe,
        result=result,
    )
    print(dest, c.save(dest, note), result["ready"], result["wall_s"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
