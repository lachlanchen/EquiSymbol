"""Charge the interrupted attempt, authenticate final weights and compare printed loss traces."""

from __future__ import annotations
import ast
from pathlib import Path
import re
import statistics
import sys
import time

from safetensors import safe_open
import numpy as np

from research.stream_legend import sha, read, write, ROOT, EVIDENCE
from research.emit_stream_inline import cpu, receipt

OUT = EVIDENCE / "excerpts"
FIT = OUT / "fit.json"
BOTH = OUT / "two-attempts.json"
TOTAL = 41670
FAILED = "60c92732b09ef9bcb2a1ec50fd2361c3117bbba736ba65137b266889a77e4411"
FIRST = OUT / "first-attempt.json"


def duration(s):
    z = re.fullmatch(r"(?:(\d+)h\s?)?(?:(\d+)min\s?)?(?:(\d+(?:\.\d+)?)s)?(?:\s?(\d+)ms)?", s)
    if not z or not s:
        raise ValueError("unrecognized unit time: " + s)
    return sum(float(a or 0) * t for a, t in zip(z.groups(), (3600, 60, 1, 0.001), strict=True))


def trace(stem, code):
    file = ROOT / ("equisymbol-excerpt-" + stem + ".log")
    lines = file.read_text().splitlines()
    body = {}
    for row in lines:
        if re.fullmatch(r"\d+ 41670 .+", row):
            step, total, loss, t, peak, norm = row.split()
            assert int(total) == TOTAL and np.isfinite([float(loss), float(t), float(norm)]).all()
            assert int(step) not in body
            body[int(step)] = [float(loss), int(peak), float(norm)]
    if list(body) != [1, 32, *range(256, TOTAL, 256), TOTAL]:
        raise ValueError("incomplete trace")
    assert (
        lines[-1] == "Memory swap peak: 0B"
        and lines[-5] == f"Main processes terminated with: code=exited/status={code}"
    )
    assert lines[2].startswith("ready 1357698 41670 129451689 ")
    return body, dict(
        exit_code=code,
        sha256=sha(file),
        observations=len(body),
        run_seconds=duration(lines[-4].removeprefix("Service runtime: ")),
        cpu_seconds=duration(lines[-3].removeprefix("CPU time consumed: ")),
        gpu_allocated=max(z[1] for z in body.values()),
        swap_peak=0,
        visual=ast.literal_eval(lines[2].split(" ", 4)[4]),
        loss_last_rounded=body[TOTAL][0],
    )


def inspect(path):
    size = n = 0
    with safe_open(str(path), framework="np") as f:
        for name in f.keys():
            v = f.get_tensor(name)
            if not np.isfinite(v).all():
                raise ValueError("nonfinite weights")
            size += v.size
            n += 1
    return dict(arrays=n, elements=size, bytes=path.stat().st_size, sha=sha(path))


def run(pin):
    t = time.perf_counter()
    cg = cpu()
    if not __debug__ or sha(FIT) != pin or sha(FIRST) != FAILED or BOTH.exists():
        raise ValueError("missing proof or repeated audit")
    before = read(FIRST)
    meta = read(FIT)
    a, old = trace("fit", 1)
    b, new = trace("retry", 0)
    assert (
        old["sha256"] == before["attempt"]["log"]
        and abs(old["run_seconds"] - before["attempt"]["seconds"]) < 0.001
    )
    assert new["visual"] == old["visual"] == meta["images"]
    assert meta["first_attempt"] == FAILED and meta["steps"] == TOTAL and before["data"] == meta["data"]
    assert all(before["replay"][k] == v for k, v in meta["minibatches"].items())
    assert meta["pass"]["actions"] == 14730201 and meta["pass"]["n"] == 1333422
    assert (
        len(a) == len(b) == len(meta["logs"])
        and meta["pass"]["micro"] == 46207
        and meta["pass"]["padded"] == 140729144
    )
    state = inspect(Path(meta["file"]))
    assert (
        state["sha"] == meta["weights"]
        and state["bytes"] == meta["bytes"]
        and meta["updated"] == 1357698
    )
    for x, k in zip(meta["logs"], a, strict=True):
        assert x["k"] == k and b[k] == [
            round(x["current"], 6),
            x["allocation"],
            round(x["peak_norm"], 3),
        ]
    err = {k: abs(a[k][0] - b[k][0]) for k in a}
    assert (
        0 < new["gpu_allocated"] == meta["cost"]["allocated"]
        and new["run_seconds"] >= meta["cost"]["wall_seconds"]
    )
    delta = dict(
        different=sum(v != 0 for v in err.values()),
        maximum=max(err.values()),
        mean=statistics.mean(err.values()),
        last=err[TOTAL],
        first_step_different=next((k for k in a if err[k]), None),
    )
    write(
        BOTH,
        dict(
            failed=FAILED,
            terminal=pin,
            verifier=sha(__file__),
            first=old,
            repeated=new,
            asset=state,
            printed_running_loss_difference=delta,
            updates_charged=2 * TOTAL,
            retained=TOTAL,
            seconds_in_units=old["run_seconds"] + new["run_seconds"],
            cpu_seconds_in_units=new["cpu_seconds"] + old["cpu_seconds"],
            cost=receipt(cg, t),
        ),
    )
    print(sha(BOTH), delta, new["run_seconds"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
