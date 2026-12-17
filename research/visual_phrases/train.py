"""Train and export the two registered phrase readers on one GPU."""

from __future__ import annotations
from time import perf_counter
import gc
import os
import sys
import math
import torch
from safetensors.torch import save_file, load_file

from research import train_stream_glance as save
from research.glyph_law.inputs import bounds
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.question_change import paths as d
from equisymbol.phrase_reader import Reader
from . import prepare as p, initialize as init, learning as task

TRIAL = p.PUBLIC / "trial.json"
CODE = (
    *init.CODE,
    "research/visual_phrases/train.py",
    "research/visual_phrases/learning.py",
    "research/reading_transfer/interaction.py",
    "research/reading_transfer/batches.py",
    "research/train_stream_glance.py",
    "radial/stream_image_pointer.py",
)
EVERY = 1024


def binding(pin):
    x = d.read(init.OUT, pin)
    return dict(
        initial=pin,
        course=x["bindings"]["course"],
        code={k: d.digest(k) for k in CODE},
        initial_parameters=x["inventory"],
        seed=task.ORDER,
        visits=task.TRAVERSALS,
        batch=task.BATCH,
        capacity=task.RUN_LIMIT,
        pair_weight=task.PAIR,
        rate=task.TUNE,
        added=task.NEW,
        torch=str(torch.__version__),
    )


def prepare(pin, arm, device, lesson):
    torch.manual_seed(task.ORDER)
    net = init.restore(pin, arm, device)
    opt = task.optimizer(net)
    assert net.training and len(net.extra) == 6
    state = save.signature(net)
    assert init.digest(net.book.codes.cpu()) == d.read(init.OUT, pin)["controls"][arm]["assignment"]
    return (
        net,
        opt,
        dict(
            arm=arm, start=state, parameters=sum(p.numel() for p in net.parameters()), data=lesson.roster
        ),
    )


def step(net, opt, dataset, i):
    return task.train(net, opt, dataset[i], i + 1, len(dataset.plan), task.weight(i, dataset.length))


def qualify(pin):
    """Test real long pages and representative shapes. Discard every warm-up change."""
    t = perf_counter()
    bounds(20, True)
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    b = binding(pin)
    checks = {}
    with job(0.8) as run:
        start = energy(run.gpus)
        course = task.Course(pin, run.device)
        n = course.length
        items = course.plan[:n]

        def volume(i):
            row = items[i]
            return (row.tokens * len(row.ids), row.width * len(row.ids), row.labels)

        long = max(range(n), key=lambda i: (items[i].tokens, volume(i)))
        full = max(range(n), key=volume)
        wide = max(range(n), key=lambda i: (items[i].width, volume(i)))
        samples = [*dict.fromkeys([full, long, wide]), *range(32)]
        check = sorted(set(samples))
        assert check and n > len(check)
        projected = []
        for mode in init.ARMS:
            net, opt, meta = prepare(pin, mode, run.device, course)
            counts = []
            times = []
            for i in (full, long):
                step(net, opt, course, i)
            torch.cuda.synchronize()
            time = perf_counter()
            for wave in (0, 1):
                x = sum(step(net, opt, course, i + n * wave) for i in check)
                counts.append(task.totals(x, len(check)))
                torch.cuda.synchronize()
                now = perf_counter()
                times.append((now - time) / len(check))
                time = now
            estimate = (times[0] + 2 * times[1]) * n
            assert save.signature(net) != meta["start"]
            del net, opt
            gc.collect()
            torch.cuda.empty_cache()
            original, _, fresh = prepare(pin, mode, run.device, course)
            assert fresh == meta and save.signature(original) == meta["start"]
            del original, _
            gc.collect()
            torch.cuda.empty_cache()
            checks[mode] = dict(
                job=meta, per_step=times, summary=counts, expected_seconds=estimate, reset=True
            )
            projected.append(estimate)
            print(mode, times, estimate, flush=True)
        cost = init.guard(t)
        d.save(
            TRIAL,
            dict(
                bindings=b,
                checks=checks,
                sample=check,
                additional=[full, long],
                admitted=bool(max(projected) < 6600 and cost["allocated"] < 20 * 2**30),
                cost=cost,
                before=start,
                after=energy(run.gpus),
            ),
        )


def paths(arm):
    if arm not in init.ARMS:
        raise ValueError("Unknown arm")
    return p.PRIVATE / arm, p.PUBLIC / (arm + ".json")


def export(net, file, trial, device):
    if file.exists():
        raise FileExistsError(file)
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in net.state_dict().items()
        if not k.startswith("extra.")
    }
    size = len(net.book.codes)
    save_file(state, str(file))
    check = Reader(size)
    check.load_state_dict(load_file(str(file)))
    assert check.inventory() == trial["bindings"]["initial_parameters"]
    assert all(torch.equal(state[k], v) for k, v in check.state_dict().items())
    return check.to(device).eval()


def summarize(data, history):
    def total(k, interval):
        return sum(r[k] for r in interval)

    last = 0
    out = []
    for i in range(task.TRAVERSALS):
        batch = [u for u in history if last < u["end"] <= (i + 1) * data.length]
        assert batch[0]["begin"] == last + 1 and batch[-1]["end"] == (i + 1) * data.length
        for a, b in zip(batch, batch[1:]):
            assert a["end"] + 1 == b["begin"]
        last = batch[-1]["end"]
        record = {
            k: total(k, batch)
            for k in (
                "questions",
                "pairs",
                "located",
                "both",
                "assigned",
                "nll",
                "binding",
                "used",
                "questions_long",
            )
        }
        assert record["questions"] == d.COUNT and record["pairs"] == d.PAIRS
        assert (
            record["used"] == data.roster["runs"]
            and record["questions_long"] == data.roster["above_512"]
        )
        assert all(math.isfinite(v) for v in record.values())
        out.append(record)
    assert last == len(data.plan) and sum(r["end"] - r["begin"] + 1 for r in history) == last
    return out


def fit(arm, trial, cursor=None):
    started = perf_counter()
    bounds(20, True)
    root, out = paths(arm)
    if out.exists() or root.exists() != bool(cursor):
        raise FileExistsError("Preserve earlier training")
    record = d.read(TRIAL, trial)
    pin = record["bindings"]["initial"]
    assert record["admitted"] and binding(pin) == record["bindings"]
    with job(0.8) as run:
        before = energy(run.gpus)
        course = task.Course(pin, run.device)
        total = len(course.plan)
        model, opt, j = prepare(pin, arm, run.device, course)
        assert j == record["checks"][arm]["job"]
        meta = dict(trial=trial, **j)
        if cursor:
            d.check(root / "cursor.json", cursor)
            state = save.resume(root, model, opt, meta)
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
            acc = acc + step(model, opt, course, i)
            n = i + 1
            if n % 128 and n % course.length:
                continue
            metrics = task.totals(acc, n - state["step"])
            acc = 0
            live["cost"] = init.guard(started)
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
            if n % EVERY == 0 or n % course.length == 0:
                save.save(root, model, opt, state)
                print("cursor", n, d.digest(root / "cursor.json"), flush=True)
            last = perf_counter()
        trials = summarize(course, state["history"])
        weights = root / "reader.safetensors"
        frozen = export(model, weights, record, run.device)
        model.eval()
        with torch.no_grad():
            # One-core float32 replay avoids atomic summation order in the GPU scatter.
            # Both encoders receive the identical final training batch.
            field = course[total - 1][0]
            sample = type(field)(*(x.cpu() for x in field))
            replay = frozen.cpu()(sample)
            assert torch.equal(replay, model.cpu()(sample))
            assert torch.isfinite(replay.max(dim=1).values).all()
        assert (
            init.digest(frozen.book.codes.cpu()) == d.read(init.OUT, pin)["controls"][arm]["assignment"]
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
        )
        live["after"] = energy(run.gpus)
        live["cost"] = init.guard(started)
        assert sum(t["cost"]["wall_seconds"] for t in state["runs"]) < 7200
        d.save(out, result)


if __name__ == "__main__":
    if sys.argv[1] == "trial":
        qualify(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
