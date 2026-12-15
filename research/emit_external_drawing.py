"""Generate once on each external enrolment with the unmodified 4-arm engine."""

from __future__ import annotations
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from research import emit_stream_rotation as original, reserve_external_drawing, reserve_drop_drawing
from research.ilm_biography_data import check, sha, read, write
from research.stream_exam_kit import load_rows

SESSIONS = {"external": reserve_external_drawing, "drop": reserve_drop_drawing}
ARMS = original.ARMS


def owner(key):
    source = SESSIONS[key]
    return source, source.PUBLIC / "freeze.json", source.PRIVATE / "outputs"


def bound(key, inputs, parent):
    data, _, _ = owner(key)
    screen = data.checked(inputs)
    check(sha(original.FREEZE) == parent and __debug__, "authenticated models")
    info = read(original.FREEZE)["bindings"]
    check(info == original.bindings(info["input"], info["ancestors"]), "models and schedule")
    return dict(
        key=key,
        inputs=inputs,
        parent=parent,
        models=info["models"],
        requests=screen["requests"],
        code=sha(Path(__file__)),
        engine=sha(original.__file__),
    )


def produce(key, inputs, parent):
    data, release, folder = owner(key)
    check(not release.exists() and not folder.exists(), "new run")
    start = perf_counter()
    torch.set_num_threads(1)
    original.run.previous.fit.data.lens.numerical()
    fit = original.fit.fit
    with fit.job(0.64) as job, TemporaryDirectory(dir=data.PRIVATE) as where:
        check(job.gpus == (0,), "single card")
        before = fit.energy(job.gpus)
        plan = bound(key, inputs, parent)
        models = original.restore(plan, job.device)
        work = Path(where)
        stamp = original.capture(models, work, data.inputs(inputs))
        check(stamp["requests"] == plan["requests"], "all requests")
        torch.cuda.synchronize()
        stamp.update(
            begin=before, end=fit.energy(job.gpus), bindings=plan, cost=fit.earlier.guard(start)
        )
        check(plan == bound(key, inputs, parent), "unchanged")
        r = stamp["cost"]
        check(
            r["allocated"] < 19 * 2**30
            and r["wall_seconds"] < 5400
            and r["cgroup_peak"] <= 16 * 2**30
            and not r["swap"],
            "limits",
        )
        work.rename(folder)
        write(release, stamp)
        print(key, sha(release), stamp["counts"], r)


def sealed(key, pin):
    data, release, folder = owner(key)
    check(__debug__ and sha(release) == pin, "release")
    r = read(release)
    proof = r["bindings"]
    check(proof == bound(key, proof["inputs"], proof["parent"]), "bindings")
    check(set(r["files"]) == original.FILES == set(f.name for f in folder.iterdir()), "files")
    check(all(sha(folder / f) == v for f, v in r["files"].items()), "content")
    return data, r, folder, load_rows(folder / "answers.jsonl.gz", r["files"]["answers.jsonl.gz"])


if __name__ == "__main__":
    produce(*sys.argv[1:])
