"""Capture all visual questions and predictions before opening reference scores."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import torch
from research import train_ilm_interaction as fit, ilm_drawing_trials as bench
from research.ilm_biography_data import check, read, write, sha
from research.stream_exam_kit import load_rows

old = bench.original
run = old.run
PUBLIC = fit.PUBLIC
PRIVATE = fit.PRIVATE / "answers"
FREEZE = PUBLIC / "freeze.json"
SESSIONS = old.SESSIONS
ARMS = fit.MODES
FILES = bench.filenames(ARMS)
PINS = old.PINS
JOB = "2b7e04fb99f9a65535d9a355bdd26795f4c1ce8fc6204a384e219f364c86034a"
CODES = (
    "research/ilm_drawing_trials.py",
    "research/emit_ilm_interaction.py",
    "research/emit_ilm_contest.py",
    "research/emit_external_drawing.py",
    "research/emit_stream_rotation.py",
    "research/emit_stream_swaps.py",
    "research/emit_stream_glance.py",
    "research/emit_stream_page_quotation.py",
    "research/emit_stream_written_controls.py",
    "research/grade_stream_glance.py",
    "research/grade_external_drawing.py",
    "research/check_external_drawing.py",
    "research/ilm_biography_data.py",
    "radial/stream_glance_reader.py",
    "research/stream_exam_kit.py",
)


def bindings(**models):
    plan = fit.authenticate(JOB, old.PARENT)
    check(set(models) == set(ARMS), "need all comparators")
    docs = []
    for k in ARMS:
        path, root = fit.paths(k)
        check(sha(path) == models[k], "terminal digests")
        r = read(path)
        check(r["registration"] == JOB and r["ancestor"] == old.PARENT and r["arm"] == k, "wrong parent")
        check(r["history"][-1]["step"] == r["steps"] == plan["base"]["total"]["steps"], "full course")
        for name, row in (("weights", r), ("ema", r["ema"]), ("project", r["auxiliary"])):
            file = root / (name + ".safetensors")
            check(str(file) == row["file"] and row["weights"] == sha(file), "different weights")
        docs.append(r)
    for name in ("initial", "initial_head", "parameters"):
        check(len({d[name] for d in docs}) == 1, "different conditions at start")
    return dict(
        models=models,
        registration=JOB,
        code={k: sha(k) for k in CODES},
        sources=PINS,
        counts={k: SESSIONS[k].checked(v)["requests"] for k, v in PINS.items()},
    )


def restore(arm, pin, device):
    return fit.old.Reader(fit.load(arm, pin, device), fit=pin)


def main(*pins):
    jobs = dict(zip(ARMS, pins, strict=True))
    start = perf_counter()
    check(__debug__ and not PRIVATE.exists() and not FREEZE.exists(), "one capture")
    torch.set_num_threads(1)
    run.previous.fit.data.lens.numerical()
    with fit.old.job(0.64) as owner, TemporaryDirectory(dir=fit.PRIVATE) as where:
        check(owner.gpus == (0,), "single GPU")
        before_energy = fit.old.energy(owner.gpus)
        plan = bindings(**jobs)
        models = {k: restore(k, v, owner.device) for k, v in plan["models"].items()}
        work = Path(where)
        sets = {}
        for key, pin in PINS.items():
            out = work / key
            out.mkdir()
            sets[key] = bench.capture(models, out, SESSIONS[key].inputs(pin))
            check(sets[key]["requests"] == plan["counts"][key], "roster")
        torch.cuda.synchronize()
        after = fit.old.energy(owner.gpus)
        check(plan == bindings(**jobs), "immutable")
        cost = fit.limits(start)
        check(cost["allocated"] < 18 * 2**30 and not cost["swap"], "GPU budget")
        release = dict(bindings=plan, panels=sets, begin=before_energy, end=after, cost=cost)
        work.rename(PRIVATE)
        write(FREEZE, release)
        print(sha(FREEZE), plan["counts"], cost)


def sealed(pin):
    check(__debug__ and sha(FREEZE) == pin, "frozen")
    r = read(FREEZE)
    b = r["bindings"]
    check(b == bindings(**b["models"]) and set(r["panels"]) == set(PINS), "source")
    for key, x in r["panels"].items():
        folder = PRIVATE / key
        check(x["requests"] == b["counts"][key], "all requests")
        check(set(x["files"]) == FILES == {p.name for p in folder.iterdir()}, "closed")
        check(all(sha(folder / p) == v for p, v in x["files"].items()), "answers")
    return r


def saved(key, release):
    r = release["panels"][key]
    parent = PRIVATE / key
    return (
        SESSIONS[key],
        r,
        parent,
        load_rows(parent / "answers.jsonl.gz", r["files"]["answers.jsonl.gz"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
