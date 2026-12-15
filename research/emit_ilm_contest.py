"""Collect two new readers at every address in both previous panels before any grading."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import torch
from safetensors.torch import load_file
from research import train_ilm_contest as fit, emit_external_drawing as before
from research.ilm_biography_data import check, read, write, sha
from research.stream_exam_kit import save_rows, load_rows

PUBLIC = fit.PUBLIC
PRIVATE = fit.PRIVATE / "answers"
FREEZE = PUBLIC / "freeze.json"
SESSIONS = before.SESSIONS
ARMS = fit.ARMS
FILES = {"answers.zip", "answers.jsonl.gz", *(k + ".logits" for k in ARMS)}
PINS = {
    "external": "1e072159cf1136d434ebb7275dd90064c7ac8a7d214b097e928b53e122923a32",
    "drop": "b4dc8e4f33609dd60ae7c86323564f8465d324fec821ff663b3b8892f25e1dbd",
}
PARENT = "8c4d3ca54d4798491efd495e1fdfc5bf231e46aa7180fb623eb270ddf1695e1a"
run = before.original.run


def evidence(arm, pin):
    path, folder = fit.paths(arm)
    check(sha(path) == pin, "training receipt")
    row = read(path)
    check(row["arm"] == arm and row["ancestor"] == PARENT and row["parameters"] == 381666, "identity")
    check(
        row["file"] == str(folder / "weights.safetensors") and sha(row["file"]) == row["weights"],
        "state",
    )
    check(row["history"][-1]["step"] == row["steps"] == row["total"] == fit.plan.STEPS, "complete")
    return row


def bindings(two, four):
    models = dict(two=two, four=four)
    records = [evidence(k, v) for k, v in models.items()]
    job = sha(fit.REG)
    reg = read(fit.REG)
    check(
        all(r["registration"] == job for r in records) and reg == fit.manifest(reg["compiled"], PARENT),
        "job",
    )
    check(
        records[0]["initial"] == records[1]["initial"]
        and records[0]["weights"] != records[1]["weights"],
        "parameters",
    )
    return dict(
        models=models,
        registration=job,
        sources=PINS,
        counts={k: SESSIONS[k].checked(v)["requests"] for k, v in PINS.items()},
        code={
            p: sha(p)
            for p in (
                "research/emit_ilm_contest.py",
                "research/emit_external_drawing.py",
                "research/emit_stream_rotation.py",
                "research/emit_stream_swaps.py",
                "radial/stream_glance_reader.py",
            )
        },
    )


def restore(arm, pin, device):
    r = evidence(arm, pin)
    net = fit.Selector("shift")
    net.load_state_dict(load_file(r["file"]), strict=True)
    check(fit.earlier.signature(net) == r["final"], "restore")
    return fit.Reader(net.to(device).eval().requires_grad_(False), fit=pin)


def capture(models, folder, sources):
    counts = Counter()
    seen = set()
    rows = []
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(folder / "answers.zip", "x", compression=ZIP_DEFLATED))
        files = {a: stack.enter_context((folder / (a + ".logits")).open("xb")) for a in ARMS}
        for chunk in run.groups(sources):
            qs = [(q, p) for r, q, p in chunk]
            pending = [r | dict(arms={}, scores={}) for r, q, p in chunk]
            state = models["two"].observe(qs)
            for k, reader in models.items():

                def log(obs, scores, k=k, state=state, pending=pending):
                    assert obs is state
                    counts["legal"] += run.previous.store_logits(k, files[k], pending, scores)

                replies = reader.choose(qs, state, record=log)
                for row, out, (_, source) in zip(pending, replies, qs, strict=True):
                    row["arms"][k] = run.emit_row(out, k, source, z, seen)
                    counts[k] += 1
            rows.extend(pending)
            if not len(rows) % 768:
                print("answered", len(rows), flush=True)
    for i, r in enumerate(rows):
        assert r["index"] == i and set(r["arms"]) == set(r["scores"]) == set(ARMS)
    save_rows(folder / "answers.jsonl.gz", rows)
    assert {k.name for k in folder.iterdir()} == FILES
    return dict(
        requests=len(rows),
        unique=len(seen),
        counts=counts,
        files={k: sha(folder / k) for k in sorted(FILES)},
        bytes=sum(k.stat().st_size for k in folder.iterdir()),
    )


def main(two, four):
    start = perf_counter()
    check(__debug__ and not PRIVATE.exists() and not FREEZE.exists(), "one capture")
    torch.set_num_threads(1)
    run.previous.fit.data.lens.numerical()
    with fit.job(0.64) as owner, TemporaryDirectory(dir=fit.PRIVATE) as where:
        check(owner.gpus == (0,), "single GPU")
        before_energy = fit.energy(owner.gpus)
        plan = bindings(two, four)
        models = {k: restore(k, v, owner.device) for k, v in plan["models"].items()}
        work = Path(where)
        sets = {}
        for key, pin in PINS.items():
            out = work / key
            out.mkdir()
            sets[key] = capture(models, out, SESSIONS[key].inputs(pin))
            check(sets[key]["requests"] == plan["counts"][key], "roster")
        torch.cuda.synchronize()
        after = fit.energy(owner.gpus)
        check(plan == bindings(two, four), "immutable")
        cost = fit.guard(start)
        check(cost["allocated"] < 19 * 2**30 and not cost["swap"], "GPU budget")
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
