"""Compare joint page reading with question-blind storage."""

from __future__ import annotations

import gc
import os
import sys
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from equisymbol.page_first import Reader
from equisymbol.phrase_reader import Reader as Bound
from research import train_stream_glance as save
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_phrases import initialize as init, train as earlier, learning as base

from research.evidence_geometry import train as old, learning as task
from . import inputs as c, learning, verify

START = old.START
CHECK = c.PUBLIC / "trial.json"
stream = old.stream
round_trip = old.round_trip


def paths(arm):
    if arm not in c.ARMS:
        raise ValueError(arm)
    return c.PRIVATE / arm, c.PUBLIC / (arm + ".json")


binding = c.binding


def prepare(arm, b, device, course):
    torch.manual_seed(learning.SEED)
    teacher = c.teacher(b, device)
    root, path = earlier.paths("bound")
    start = d.read(path, b["parent"]["fit"])
    assert start["job"]["data"] == course.roster
    net = learning.Student(len(teacher.book.codes), joint=arm == "joint")
    reference = Bound(len(teacher.book.codes))
    reference.load_state_dict(load_file(str(d.check(root / "reader.safetensors", start["weights"]))))
    assert save.signature(reference) == b["parent"]["signature"]
    net.inherit(reference)
    assert init.digest(net.book.codes) == d.read(init.OUT, START)["controls"]["bound"]["assignment"]
    key = save.signature(net)
    run = learning.Run.create(arm, net.to(device), teacher)
    meta = dict(
        arm=arm,
        start=key,
        data=course.roster,
        seed=learning.SEED,
        parameters=sum(p.numel() for p in net.parameters()),
        retained=[1, 2, 3, 5, 6],
    )
    return run, meta


def summarize(course, history, arm):
    assert arm in c.ARMS and all(v["alpha"] == 0 for v in history)
    rows = old.summarize(course, history, "forecast" if arm == "predict" else "posterior")
    for row in rows:
        row["passage_runs"] = row.pop("covered_runs")
        row["passage_cells"] = row.pop("covered_marks")
    return rows


def trial(rule):
    started = perf_counter()
    bounds(20, True)
    out = CHECK
    if out.exists():
        raise FileExistsError(out)
    c.PRIVATE.mkdir(exist_ok=True, parents=True)
    b = binding(rule)
    with job(0.8) as worker:
        before = energy(worker.gpus)
        # Tests are independent of all measured pages.
        comparison = old.numerical(worker.device)
        course = base.Course(START, worker.device)
        study = verify.check_corpus(course)
        n = course.length
        rows = course.plan[:n]

        def volume(i):
            return (len(rows[i].ids) * rows[i].tokens, len(rows[i].ids) * rows[i].width, rows[i].labels)

        long = max(range(n), key=lambda i: (rows[i].tokens, volume(i)))
        wide = max(range(n), key=lambda i: (rows[i].width, volume(i)))
        full = max(range(n), key=volume)
        check = sorted({long, wide, full, *range(32)})
        checks = {}
        for arm in c.ARMS:
            run, meta = prepare(arm, b, worker.device, course)
            identity = verify.verify(run, course)
            start = stream(run.draw)
            for i in (full, long):
                run.step(course, i)
            replay = round_trip(run, meta)
            assert replay["state"] != meta["start"]
            torch.cuda.synchronize()
            counts = []
            rates = []
            for epoch in (0, 1):
                mark = perf_counter()
                result = sum(run.step(course, epoch * n + i) for i in check)
                counts.append(task.totals(result, len(check)))
                torch.cuda.synchronize()
                rates.append((perf_counter() - mark) / len(check))
            estimate = (rates[0] + 2 * rates[1]) * n
            assert save.signature(run.teacher) == b["teacher"]
            assert all(
                r["covered_marks"] > 0
                and r["divergence"] > 0
                and ((r["distance"] == 0) == (arm != "predict"))
                for r in counts
            )
            del run
            gc.collect()
            torch.cuda.empty_cache()
            reset, second = prepare(arm, b, worker.device, course)
            assert meta == second and stream(reset.draw) == start and not reset.optimizer.state
            del reset
            gc.collect()
            torch.cuda.empty_cache()
            checks[arm] = dict(
                job=meta,
                storage=identity,
                restoration=replay,
                per_step=rates,
                summary=counts,
                expected_seconds=estimate,
                reset=True,
            )
            print("checked", arm, estimate, flush=True)
        cost = c.guard(started)
        assert len({v["job"]["start"] for v in checks.values()}) == 1
        assert len({v["restoration"]["mask"] for v in checks.values()}) == 1
        assert all(
            len({v["summary"][i]["covered_marks"] for v in checks.values()}) == 1 for i in range(2)
        )
        ok = max(x["expected_seconds"] for x in checks.values()) < 6600
        d.save(
            out,
            dict(
                bindings=b,
                checks=checks,
                numerical=comparison,
                pairs=study,
                sample=check,
                additional=[full, long],
                admitted=ok and cost["allocated"] < 19 * 2**30,
                before=before,
                after=energy(worker.gpus),
                cost=cost,
            ),
        )
        print(out, d.digest(out), flush=True)


def export(model, file):
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith(("extra.", "predict."))
    }
    check = Reader(len(model.book.codes), joint=model.joint).eval().requires_grad_(False)
    if file.exists():
        raise FileExistsError(file)
    save_file(state, str(file))
    check.load_state_dict(load_file(str(file)))
    assert all(torch.equal(state[k], v) for k, v in check.state_dict().items())
    assert check.inventory()["floating"] == sum(v.numel() for v in check.parameters())
    return check


def fit(arm, trial, cursor=None):
    started = perf_counter()
    bounds(20, True)
    root, out = paths(arm)
    if out.exists() or root.exists() != bool(cursor):
        raise FileExistsError("Preserve earlier training")
    record = d.read(CHECK, trial)
    b = record["bindings"]
    pin = START
    assert record["admitted"] and binding(b["protocol"]) == b
    with job(0.8) as run:
        before = energy(run.gpus)
        course = base.Course(pin, run.device)
        total = len(course.plan)
        learner, j = prepare(arm, b, run.device, course)
        model = learner.model
        opt = learner.optimizer
        assert j == record["checks"][arm]["job"]
        meta = dict(trial=trial, **j)
        if cursor:
            d.check(root / "cursor.json", cursor)
            state = save.resume(root, model, opt, meta)
            learner.draw.set_state(state["mask"])
        else:
            root.mkdir()
            state = dict(job=meta, step=0, runs=[], history=[])
        live = dict(
            invocation=os.environ["INVOCATION_ID"], before=before, cursor=cursor, start=state["step"]
        )
        state["runs"].append(live)
        last = perf_counter()
        acc = 0
        for i in range(state["step"], total):
            acc = acc + learner.step(course, i)
            n = i + 1
            if n % 128 and n % course.length:
                continue
            metrics = task.totals(acc, n - state["step"])
            acc = 0
            live["cost"] = c.guard(started)
            assert sum(t["cost"]["wall_seconds"] for t in state["runs"]) < 7200
            now = perf_counter()
            line = dict(begin=state["step"] + 1, end=n, seconds=now - last, **metrics)
            state["step"] = n
            state["history"].append(line)
            print(
                "learn",
                arm,
                n,
                total,
                round(metrics["nll"] / metrics["questions"], 5),
                round(metrics["located"] / metrics["questions"], 5),
                round(metrics["alpha"], 5),
                round(now - started, 3),
                live["cost"]["allocated"],
                flush=True,
            )
            if n % earlier.EVERY == 0 or n % course.length == 0:
                state["mask"] = learner.draw.get_state()
                save.save(root, model, opt, state)
                print("cursor", n, d.digest(root / "cursor.json"), flush=True)
            last = perf_counter()
        trials = summarize(course, state["history"], arm)
        if learner.teacher is not None:
            assert save.signature(learner.teacher) == b["teacher"]
        weights = root / "reader.safetensors"
        frozen = export(model, weights)
        model.eval().requires_grad_(False)
        with torch.no_grad():
            # One-core float32 replay avoids atomic summation order in the GPU scatter.
            # The deployed model and its parent use the identical final training batch.
            field = course[total - 1][0]
            sample = type(field)(*(x.cpu() for x in field))
            replay = frozen.cpu()(sample)
            assert torch.equal(replay, model.cpu()(sample))
            assert torch.isfinite(replay.max(dim=1).values).all()
        assert (
            init.digest(frozen.book.codes.cpu())
            == d.read(init.OUT, pin)["controls"]["bound"]["assignment"]
        )
        log = root / "history.json"
        d.save(log, state["history"])
        result = dict(
            job=meta,
            runs=state["runs"],
            traversals=trials,
            steps=total,
            inventory=frozen.inventory(),
            weights=d.digest(weights),
            bytes=weights.stat().st_size,
            final=save.signature(frozen),
            export_check=dict(rows=len(replay), precision="cpu-float32", logits_equal=True),
            history=d.digest(log),
            cursor=d.digest(root / "cursor.json"),
            mask_state=stream(learner.draw),
        )
        live["after"] = energy(run.gpus)
        live["cost"] = c.guard(started)
        assert sum(t["cost"]["wall_seconds"] for t in state["runs"]) < 7200
        d.save(out, result)
        print("sealed", out, d.digest(out), flush=True)


if __name__ == "__main__":
    kind, *args = sys.argv[1:]
    if kind == "trial":
        trial(*args)
    else:
        fit(kind, *args)
